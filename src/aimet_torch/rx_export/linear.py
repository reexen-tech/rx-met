"""Export biased Linear as one fused compute op at every input rank."""
from types import MethodType

import onnx
import torch.nn as nn
import torch.nn.functional as F

from .postprocess.io_utils import load_encodings, save_encodings


def _forward(self, input):
    if input.dim() == 2:
        return F.linear(input, self.weight, self.bias)
    # Reshapes preserve the input/output quantization grids. Keeping the bias
    # inside Gemm avoids inventing a grid for a MatMul -> Add intermediate.
    output = F.linear(input.reshape(-1, self.in_features), self.weight, self.bias)
    return output.reshape(*input.shape[:-1], self.out_features)


def prepare_linear_export(model):
    """Adapt only the disposable unquantized export copy, retaining parameters.

    Bias-free Linear already exports to one MatMul for arbitrary input ranks.
    Do not override subclasses that may implement different forward semantics.
    """
    names = []
    for name, module in model.named_modules():
        if type(module) is nn.Linear and module.bias is not None:
            module.forward = MethodType(_forward, module)
            names.append(name)
    return names


def restore_linear_names(onnx_path, names):
    """Assign each adapted module's encoding key to its sole Gemm node.

    AIMET markers associate all surrounding shape operations with the same
    module. Swap names if the input Reshape currently owns the unsuffixed name.
    No encoding values or tensor/parameter names are changed here.
    """
    graph = onnx.load(onnx_path)
    changed = False
    for name in names:
        nodes = [node for node in graph.graph.node
                 if node.name == name or node.name.startswith(name + '#')]
        compute = [node for node in nodes if node.op_type == 'Gemm']
        if not compute:
            continue  # An unused module may be absent from the traced graph.
        if len(compute) != 1:
            raise RuntimeError(f'Linear {name}: expected one fused Gemm, found {len(compute)}')
        target = compute[0]
        if target.name != name:
            previous = target.name
            for node in nodes:
                if node.name == name:
                    node.name = previous
            target.name = name
            changed = True
    if changed:
        onnx.save(graph, onnx_path)


def finalize_static_matmul_encodings(onnx_path, encodings_path, model, expected):
    """为内部规范化的矩阵权重记录最终 ONNX 中的逐通道轴。"""
    modules = [(name, module) for name, module in model.named_modules()
               if getattr(module, '_rx_matmul_source', None) is not None]
    if not modules:
        return
    graph = onnx.load(onnx_path)
    nodes = {node.name: node for node in graph.graph.node}
    initializers = {value.name: value for value in graph.graph.initializer}
    actual = load_encodings(encodings_path)
    changed = False
    for name, module in modules:
        key = f'{name}.weight'
        reference = expected.get('param_encodings', {}).get(key)
        if not isinstance(reference, dict) or reference.get('enc_type') != 'PER_CHANNEL':
            continue
        node = nodes.get(name)
        if (node is None or node.op_type != 'MatMul' or node.domain not in ('', 'ai.onnx')
                or len(node.input) != 2 or node.input[1] != key or key not in initializers):
            raise RuntimeError(f'Normalized MatMul {name}: expected one constant right weight {key}')
        shape = tuple(initializers[key].dims)
        if len(shape) != 2 or shape != (module.weight.shape[1], module.weight.shape[0]):
            raise RuntimeError(f'Normalized MatMul {name}: exported weight shape {shape} '
                               f'does not match transposed Linear weight {tuple(module.weight.shape)}')

        # Linear 内部权重是 [输出通道, 输入通道]，无 bias 导出会将它折叠为
        # MatMul 右侧的 [输入通道, 输出通道]。scale 顺序不变，轴必须从 0 变为 1。
        # 方阵不能靠 scale 数量区分行列，因此把最终轴明确写入公共编码的轴字段。
        axis = len(shape) - 1
        reference['axis'] = axis
        record = actual.get('param_encodings', {}).get(key)
        if isinstance(record, dict):
            if 'axis' in record and (type(record['axis']) is not int or record['axis'] != axis):
                raise RuntimeError(f'Normalized MatMul {name}: conflicting exported weight axis')
            record['axis'] = axis
            changed = True
        # 编码缺失仍交给严格校验报错，不能为了补轴而创建或补造权重量化参数。
    if changed:
        save_encodings(actual, encodings_path)
