"""Fold Gemm coefficients into exclusive constants before choosing quantization grids."""

from __future__ import annotations

import copy
from collections import defaultdict
import math

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from .linear import validate_shared_gemm_parameters


def _coefficients(node):
    values = {'alpha': 1., 'beta': 1.}
    for attribute in node.attribute:
        if attribute.name in values:
            if attribute.type != onnx.AttributeProto.FLOAT or not math.isfinite(attribute.f):
                raise ValueError(f'Gemm {node.name!r}: {attribute.name} must be a finite float')
            values[attribute.name] = float(attribute.f)
    return values['alpha'], values['beta']


def validate_gemm_coefficients(model: onnx.ModelProto) -> None:
    """Prevent late folding of a Gemm whose parameter grids are already fixed."""
    validate_shared_gemm_parameters(model)
    for node in model.graph.node:
        if node.op_type == 'Gemm' and node.domain in ('', 'ai.onnx'):
            alpha, beta = _coefficients(node)
            if alpha != 1 or beta != 1:
                raise ValueError(
                    f'Gemm {node.name!r} retains alpha={alpha:g}, beta={beta:g}. '
                    'Normalize Gemm coefficients before calibration and recalibrate; '
                    'existing encodings cannot be applied after folding the parameters.')


def _captured_by_subgraph(graph, name):
    """A lexical use is another consumer of the outer parameter."""
    local = {value.name for value in (*graph.input, *graph.initializer)}
    local.update(output for node in graph.node for output in node.output)
    if name in local:
        return False
    if any(name in node.input for node in graph.node) or any(value.name == name for value in graph.output):
        return True
    return any(_captured_by_subgraph(child, name) for node in graph.node for child in _subgraphs(node))


def _subgraphs(node):
    for attribute in node.attribute:
        if attribute.type == onnx.AttributeProto.GRAPH:
            yield attribute.g
        elif attribute.type == onnx.AttributeProto.GRAPHS:
            yield from attribute.graphs


def normalize_gemm_coefficients(model: onnx.ModelProto) -> tuple[onnx.ModelProto, list[dict]]:
    """Return a copy with alpha folded into B and beta into C, plus changed nodes.

    Only exclusive FP32 initializers or standard Constant outputs are folded.
    Tensor names and transpose attributes are preserved, so calibration and
    compiler export can use the same normalized model and parameter identities.
    Constant B/C inputs of a changed Gemm become initializers even when their
    own coefficient is one, preserving both parameter roles in QuantSim.
    """
    validate_shared_gemm_parameters(model)
    result = copy.deepcopy(model)
    sources = defaultdict(list)
    graph_inputs = {value.name for value in result.graph.input}
    for tensor in result.graph.initializer:
        sources[tensor.name].append(tensor)
    for node in result.graph.node:
        if node.op_type == 'Constant' and node.domain in ('', 'ai.onnx') and len(node.output) == 1:
            sources[node.output[0]].append(node)
    removed_constants = set()

    def fold(name, coefficient, node, role):
        if name in graph_inputs:
            raise ValueError(f'Gemm {node.name!r}: {role} {name!r} is dynamic or overridable; '
                             'coefficient folding requires an exclusive constant parameter')
        if len(sources[name]) != 1:
            raise ValueError(f'Gemm {node.name!r}: {role} {name!r} must be an exclusive constant parameter')
        if coefficient != 1 and any(_captured_by_subgraph(child, name)
                                    for owner in result.graph.node for child in _subgraphs(owner)):
            raise ValueError(f'Shared Gemm parameter {name!r}: a subgraph also uses the parameter '
                             f'scaled by Gemm {node.name!r}')
        source, = sources[name]
        if isinstance(source, onnx.TensorProto):
            tensor = source
        else:
            attributes = {attr.name: helper.get_attribute_value(attr) for attr in source.attribute}
            if isinstance(attributes.get('value'), onnx.TensorProto):
                tensor = attributes['value']
            elif 'value_float' in attributes:
                tensor = numpy_helper.from_array(np.asarray(attributes['value_float'], dtype=np.float32), name)
            elif 'value_floats' in attributes:
                tensor = numpy_helper.from_array(np.asarray(attributes['value_floats'], dtype=np.float32), name)
            else:
                raise ValueError(f'Gemm {node.name!r}: {role} {name!r} must be an FP32 constant')
        if tensor.data_type != TensorProto.FLOAT:
            raise ValueError(f'Gemm {node.name!r}: coefficient folding requires FP32 {role} {name!r}')
        values = numpy_helper.to_array(tensor)
        if not np.all(np.isfinite(values)):
            raise ValueError(f'Gemm {node.name!r}: {role} {name!r} must contain finite values')
        with np.errstate(over='ignore', invalid='ignore'):
            scaled = values * np.float32(coefficient)
        if not np.all(np.isfinite(scaled)):
            raise ValueError(f'Gemm {node.name!r}: coefficient folding overflows FP32 {role} {name!r}')
        replacement = numpy_helper.from_array(scaled, name)
        if isinstance(source, onnx.TensorProto):
            source.CopyFrom(replacement)
        else:
            result.graph.initializer.append(replacement)
            sources[name] = [result.graph.initializer[-1]]
            removed_constants.add(name)

    def is_constant_node(name):
        return len(sources[name]) == 1 and isinstance(sources[name][0], onnx.NodeProto)

    changes = []
    for index, node in enumerate(result.graph.node):
        if node.op_type != 'Gemm' or node.domain not in ('', 'ai.onnx'):
            continue
        alpha, beta = _coefficients(node)
        if alpha == 1 and beta == 1:
            continue
        if len(node.input) < 2 or not node.input[1]:
            raise ValueError(f'Gemm {node.name!r}: a weight input is required')
        bias = node.input[2] if len(node.input) > 2 and node.input[2] else None
        if alpha != 1 or is_constant_node(node.input[1]):
            fold(node.input[1], alpha, node, 'weight')
        if bias is not None and (beta != 1 or is_constant_node(bias)):
            fold(bias, beta, node, 'bias')
        changes.append({'name': node.name or f'Gemm[{index}]', 'node_index': index,
                        'alpha': alpha, 'beta': beta, 'weight': node.input[1], 'bias': bias})
        for attribute in node.attribute:
            if attribute.name in ('alpha', 'beta'):
                attribute.CopyFrom(helper.make_attribute(attribute.name, 1.))

    if removed_constants:
        nodes = [node for node in result.graph.node
                 if not (node.op_type == 'Constant' and node.domain in ('', 'ai.onnx')
                         and len(node.output) == 1 and node.output[0] in removed_constants)]
        result.graph.ClearField('node')
        result.graph.node.extend(nodes)
    return result, changes
