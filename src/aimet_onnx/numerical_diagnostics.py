"""Failure-only diagnostics for ONNX calibration and evaluation."""

import copy
import json

import numpy as np
import onnx
import onnxruntime as ort


def _suggest(nodes, *, inputs_only=False):
    setting = "is_input_quantized" if inputs_only else "is_quantized"
    changes = {n.name: {setting: False} for n in nodes if n is not None and n.name}
    if not changes:
        return "请检查原模型和输入数据。"
    snippet = json.dumps({"layer_name_config": changes}, ensure_ascii=False)
    return f"若目标支持浮点计算，可尝试将以下规则合并到 JSON2，重新校准并用相同输入复测。\n{snippet}"


def _division_hint(model, node, values, quantized):
    name = node.input[1]
    producers = {v: n for n in model.graph.node for v in n.output}
    tensor = values.get(name)
    if tensor is None:
        weight = next((t for t in model.graph.initializer if t.name == name), None)
        if weight is None:
            return ""
        tensor = onnx.numpy_helper.to_array(weight)
    zeros = np.count_nonzero(tensor == 0)
    if not zeros:
        return ", denominator_zeros=0。分母没有零值，请检查输入范围和除法溢出。"
    port = f"{node.name}.input[1]"
    detail = f", denominator_zeros={zeros}\n检测到除零。分母 {port}（{name}）有 {zeros} 个零值。"
    if not quantized:
        return detail + "请检查浮点模型的分母计算和输入数据。"
    producer = producers.get(name)
    if producer is not None and producer.op_type in ("QcQuantizeOp", "QuantizeLinear"):
        original = values.get(producer.input[0])
        if original is not None and original.shape == tensor.shape:
            lost = np.count_nonzero(np.isfinite(original) & (original != 0) & (tensor == 0))
            if lost:
                detail += f"其中 {lost} 个值在该量化步骤由非零变为零。"
            else:
                detail += "这些位置在本次量化前已为零，请向上游检查。"
        producer = producers.get(producer.input[0])
    detail += "请对比相同输入下浮点模型的分母，检查上游小正数是否被舍入为零。"
    if producer is not None and producer.op_type in ("Add", "Sqrt", "Pow", "ReduceMean"):
        detail += f"上游节点为 {producer.name} ({producer.op_type})。"
        return detail + _suggest([producer, node])
    return detail + _suggest([node])


def describe(model, tensor, value, *, values=None, quantized=True):
    value = np.asarray(value)
    producer = next((n for n in model.graph.node if tensor in n.output), None)
    node = f"{producer.name} ({producer.op_type})" if producer else "graph input/initializer"
    consumers = [(n, i) for n in model.graph.node for i, name in enumerate(n.input) if name == tensor]
    ports = [f"{n.name}.input[{i}]" for n, i in consumers]
    detail = (f"node={node}, tensor={tensor}, shape={value.shape}, "
              f"NaN={np.count_nonzero(np.isnan(value))}, +Inf={np.count_nonzero(np.isposinf(value))}, "
              f"-Inf={np.count_nonzero(np.isneginf(value))}, consumers={ports[:4]}")
    if not value.size or np.isfinite(value).all():
        return detail
    if producer is not None and producer.op_type == "Div" and values is not None:
        return detail + _division_hint(model, producer, values, quantized)
    masks = [n for n, i in consumers if n.op_type == "Where" and i in (1, 2)]
    if quantized and masks and np.isneginf(value).all():
        return (detail + "\n该张量全部为 -Inf，无法建立校准直方图。若这是有意使用的掩码，"
                "可关闭对应 Where 的输入量化，这会影响该节点的所有数据输入。"
                + _suggest(masks, inputs_only=True))
    return detail + "\n请用相同输入检查浮点模型。若仅量化后异常，请核对该节点及上游的量化范围和位宽。"


def trace_nonfinite(source, session, feed, index):
    """Trace only nonfinite edges reaching the failed output, not unrelated mask literals."""
    if hasattr(source, "model") and hasattr(source.model, "model"):
        model = copy.deepcopy(source.model.model)
    elif isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        model = onnx.load(source)
    else:
        return ""
    outputs = {v.name for v in model.graph.output}
    target = session.get_outputs()[index].name
    producers = {name: n for n in model.graph.node for name in n.output if name}
    # Appending output declarations keeps the simulator's live QDQ bindings.
    for name in producers.keys() - outputs:
        model.graph.output.add().name = name
    probe = ort.InferenceSession(model.SerializeToString(), getattr(source, "_ort_session_options", None),
                                 providers=session.get_providers())
    values = dict(zip([o.name for o in probe.get_outputs()], probe.run(None, feed)))
    values.update(feed)
    invalid = {name for name, value in values.items()
               if isinstance(value, np.ndarray) and value.dtype.kind == "f" and not np.isfinite(value).all()}
    if target not in invalid:
        return ""
    while target in producers:
        node = producers[target]
        ancestor = next((x for x in node.input if x in invalid), None)
        if ancestor is None:
            break
        target = ancestor
    return describe(model, target, values[target], values=values, quantized=hasattr(source, "session"))
