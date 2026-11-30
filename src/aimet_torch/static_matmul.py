"""Normalize static matrix operands before creating quantizers."""
from __future__ import annotations

import builtins
from dataclasses import dataclass
import operator

import torch
from torch import nn
from torch.fx import GraphModule, Node

from aimet_common.utils import AimetLogger
from aimet_torch._base.nn.modules.custom import MatMul


_logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.ModelPreparer)
_VIEW_METHODS = {"view", "reshape", "flatten", "squeeze", "unsqueeze", "transpose",
                 "permute", "t", "contiguous", "detach"}
_VIEW_FUNCTIONS = {torch.reshape, torch.flatten, torch.squeeze, torch.unsqueeze,
                   torch.transpose, torch.permute, torch.t}


def _left_activation(value):
    # 向量乘法没有倒数第二轴；F.linear 已能直接处理一维激活。
    return value if value.dim() == 1 else value.transpose(-1, -2)


def _restore_output(value, activation, constant_operand, constant_rank):
    # 左常量转成右权重后恢复输出方向；补回原常量参与广播的前导 1 维。
    # 这些只是布局变换，不能额外建立量化网格；ONNX 会追踪为标准布局算子。
    vector = activation.dim() == 1
    if constant_operand == 0 and not vector:
        value = value.transpose(-1, -2)
    rank = constant_rank - int(vector)
    if value.dim() < rank:
        value = value.reshape((1,) * (rank - value.dim()) + tuple(value.shape))
    return value


@dataclass
class _StaticValue:
    value: torch.Tensor
    source: str
    parameter: nn.Parameter | None
    trainable: bool
    nodes: frozenset[Node]


def _attribute(model, name):
    value = model
    for part in name.split("."):
        value = getattr(value, part)
    return value


def _static_value(model, node):
    if not isinstance(node, Node):
        return None
    if node.op == "get_attr":
        value = _attribute(model, node.target)
        if isinstance(value, torch.Tensor):
            parameter = value if isinstance(value, nn.Parameter) else None
            return _StaticValue(value, node.target, parameter,
                                parameter is not None and parameter.requires_grad,
                                frozenset((node,)))
        return None
    method = node.op == "call_method" and node.target in _VIEW_METHODS
    function = node.op == "call_function" and node.target in _VIEW_FUNCTIONS
    property_view = (node.op == "call_function" and node.target is builtins.getattr
                     and len(node.args) == 2 and node.args[1] in ("T", "mT"))
    if not (method or function or property_view) or not node.args:
        return None
    source = _static_value(model, node.args[0])
    if source is None:
        return None
    # 只追踪有明确来源的静态形状/转置视图，不执行任意用户函数或依赖激活的计算。
    dynamic = []
    torch.fx.map_arg((node.args[1:], node.kwargs), lambda value: dynamic.append(value))
    if dynamic:
        return None
    args = (source.value, *node.args[1:])
    with torch.no_grad():
        value = (getattr(source.value, args[1]) if property_view else
                 getattr(source.value, node.target)(*args[1:], **node.kwargs)
                 if method else node.target(*args, **node.kwargs))
    return _StaticValue(value, source.source, source.parameter,
                        source.trainable and node.target != "detach",
                        source.nodes | {node})


def _operands(model, node):
    if node.op == "call_module":
        if type(model.get_submodule(node.target)) is not MatMul:
            return None
        names = (("x", "input"), ("y", "other"))
    elif node.op == "call_function" and node.target in (torch.matmul, operator.matmul):
        names = (("input",), ("other",))
    elif node.op == "call_method" and node.target in ("matmul", "__matmul__"):
        names = (("input",), ("other",))
    else:
        return None
    operands = list(node.args)
    for index in range(len(operands), 2):
        value = next((node.kwargs[key] for key in names[index] if key in node.kwargs), None)
        operands.append(value)
    return operands if len(operands) == 2 and all(isinstance(x, Node) for x in operands) else None


def _storage_key(value):
    if value.device.type == 'meta':
        return ('meta', id(value))
    try:
        return (str(value.device), value.untyped_storage().data_ptr())
    except (RuntimeError, NotImplementedError):
        return ('tensor', id(value))


def _has_hooks(module):
    return any(getattr(module, name, None) for name in
               ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks'))


def _writes_value(model, node, value):
    if node.op == 'call_method':
        name = str(node.target)
        return (node.args and node.args[0] is value and
                ((name.endswith('_') and not name.startswith('__')) or name == '__setitem__'))
    if node.op == 'call_function':
        if node.kwargs.get('inplace', False) and value in node.args:
            return True
        outputs = []
        torch.fx.map_arg(node.kwargs.get('out'), lambda item: outputs.append(item))
        if value in outputs:
            return True
        name = getattr(node.target, '__name__', '')
        schema = getattr(node.target, '_schema', None)
        mutable = (node.target in (operator.setitem, operator.iadd, operator.imul, operator.isub)
                   or name.endswith('_') or bool(getattr(schema, 'is_mutable', False)))
        arguments = []
        torch.fx.map_arg((node.args, node.kwargs), lambda item: arguments.append(item))
        # foreach 原地算子的写入目标在列表中；可变 schema 还可能使用命名参数。
        # 对已知有写入的调用保守覆盖全部实参，不能只比较第一个实参对象。
        return mutable and value in arguments
    if node.op == 'call_module':
        module = model.get_submodule(node.target)
        return bool(getattr(module, 'inplace', False)) or _has_hooks(module)
    return False


def _fresh_result(model, node):
    # 只在能证明结果不与输入共享存储时停止别名传播；未知视图继续保守追踪。
    # 这样 view_as/expand/split 等不会因为漏列某个视图名称而掩盖后续写入。
    if node.op == 'call_method':
        return node.target in {'matmul', 'mm', 'bmm', 'clone', 'add', 'sub', 'mul', 'div'}
    if node.op == 'call_function':
        return node.target in {torch.matmul, torch.mm, torch.bmm, torch.clone,
                               torch.add, torch.sub, torch.mul, torch.div,
                               operator.matmul, operator.add, operator.sub, operator.mul,
                               operator.truediv}
    if node.op == 'call_module':
        module = model.get_submodule(node.target)
        return not _has_hooks(module) and type(module) in {
            MatMul, nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
            nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
            nn.LayerNorm, nn.ReLU, nn.Sigmoid, nn.Tanh, nn.Softmax, nn.GELU}
    return False


def _mutable_storages(graphs):
    mutable = set()
    for model in graphs:
        for node in model.graph.nodes:
            if node.op != 'call_module':
                continue
            called = model.get_submodule(node.target)
            if isinstance(called, GraphModule):
                continue  # 可展开的子图在本轮统一分析，不能把全部子图常量都降为动态。
            # 叶子模块可在内部更新 running_mean 等状态，FX 用户链看不到这些写入。
            # 同一存储的 _tensor_constant 别名也必须保持动态，不能冻结为 Linear 快照。
            states = list(called.buffers())
            states.extend(parameter for parameter in called.parameters() if not parameter.requires_grad)
            for child in called.modules():
                states.extend(value for value in vars(child).values() if isinstance(value, torch.Tensor))
            mutable.update(_storage_key(value) for value in states)
        for origin in model.graph.nodes:
            if origin.op != 'get_attr':
                continue
            tensor = _attribute(model, origin.target)
            if not isinstance(tensor, torch.Tensor):
                continue
            pending, visited = [origin], set()
            while pending:
                value = pending.pop()
                if value in visited:
                    continue
                visited.add(value)
                for user in value.users:
                    if _writes_value(model, user, value):
                        mutable.add(_storage_key(tensor))
                    if _fresh_result(model, user):
                        continue
                    if user.op == 'call_module':
                        called = model.get_submodule(user.target)
                        if not type(called).__module__.startswith(('torch.nn.', 'aimet_torch._base.nn.modules.custom')):
                            mutable.add(_storage_key(tensor))
                    elif user.op == 'call_function':
                        owner = getattr(user.target, '__module__', '')
                        if user.target is not builtins.getattr and not owner.startswith(('torch', '_operator', 'operator')):
                            mutable.add(_storage_key(tensor))
                    if user.op != 'output':
                        pending.append(user)
    return mutable


def _uses_owner(model, source, excluded=()):
    owner, _, _ = source.rpartition(".")
    return any(node.op == "call_module" and node not in excluded
               and (owner == node.target or owner.startswith(node.target + "."))
               for node in model.graph.nodes)


def _make_linear(value, trainable, training):
    # 不执行随机初始化，避免仅准备量化模型就改变用户的随机状态。
    linear = nn.Linear.__new__(nn.Linear)
    nn.Module.__init__(linear)
    linear.in_features = value.shape[1]
    linear.out_features = value.shape[0]
    linear.register_parameter("weight", nn.Parameter(value.detach().clone(), requires_grad=trainable))
    linear.register_parameter("bias", None)
    linear.train(training)
    return linear


def _normalize_graph(model, mutable_storages, shared_trainable_storages):
    plans = []
    trainable_sources = set()
    nodes = list(model.graph.nodes)
    for node in nodes:
        operands = _operands(model, node)
        if operands is None:
            continue
        sources = [_static_value(model, value) for value in operands]
        # get_attr 只说明数据来自模型状态；前向中写入的 buffer 仍是动态数据。
        sources = [source if source is None or
                   _storage_key(_attribute(model, source.source)) not in mutable_storages
                   else None for source in sources]
        if sum(source is not None for source in sources) != 1:
            continue  # 动态×动态仍是两个激活；两个静态操作数不属于权重×激活的规则。
        if node.kwargs.get('out') is not None:
            raise ValueError(f"{node.name}: static MatMul with an out= tensor is unsupported")
        side = 0 if sources[0] is not None else 1
        source = sources[side]
        value = source.value
        if not value.is_floating_point():
            continue
        if (value.layout != torch.strided or value.dim() < 2
                or any(size != 1 for size in value.shape[:-2]) or not value.numel()):
            raise ValueError(f"{node.name}: static MatMul weight {source.source} has unsupported "
                             f"shape {tuple(value.shape)}; expected a matrix with optional leading ones")
        if node.op == "call_module" and sum(n.op == "call_module" and n.target == node.target
                                             for n in nodes) != 1:
            raise ValueError(f"{node.target}: reused static MatMul module; prepare_model must first "
                             "give each call its own module")
        if _storage_key(_attribute(model, source.source)) in shared_trainable_storages:
            raise ValueError(f"{node.name}: shared trainable static MatMul weight "
                             f"{source.source} requires an explicit shared-weight mapping")
        if source.parameter is not None and source.parameter.requires_grad:
            aliases = [name for name, parameter in model.named_parameters(remove_duplicate=False)
                       if parameter is source.parameter]
            outside = any(user not in source.nodes and user is not node
                          for origin in source.nodes for user in origin.users)
            # detach 只禁止此边的梯度，并不阻止源 Parameter 在其他路径更新。
            # 检查源参数而非视图的 trainable 标志，不能把共享更新关系冻结成快照。
            if (id(source.parameter) in trainable_sources or len(aliases) != 1 or outside
                    or _uses_owner(model, source.source, (node,))):
                raise ValueError(f"{node.name}: shared trainable static MatMul weight "
                                 f"{source.source} requires an explicit shared-weight mapping")
            trainable_sources.add(id(source.parameter))
        plans.append((node, operands, side, source))

    records = []
    for node, operands, side, source in plans:
        value = source.value.reshape(source.value.shape[-2:])
        weight = value if side == 0 else value.transpose(0, 1)
        linear = _make_linear(weight, source.trainable, model.training)
        if node.op == "call_module":
            name = node.target
        else:
            name = node.name
            while hasattr(model, name):
                name += "_linear"
        record = {"constant_operand": side, "source_name": source.source,
                  "source_shape": list(source.value.shape), "weight_shape": list(weight.shape),
                  "weight_axis": 0, "trainable": source.trainable, "module_name": name}
        linear._rx_matmul_source = record
        model.set_submodule(name, linear)
        activation = operands[1 - side]
        with model.graph.inserting_before(node):
            current = (model.graph.call_function(_left_activation, (activation,))
                       if side == 0 else activation)
            result = model.graph.call_module(name, (current,))
            output = model.graph.call_function(_restore_output,
                                                (result, activation, side, source.value.dim()))
        result.meta.update(node.meta)
        node.replace_all_uses_with(output)
        model.graph.erase_node(node)
        records.append(record)
        _logger.info("Static MatMul %s: input[%d] %s %s -> Linear weight %s, channel axis 0",
                     name, side, source.source, tuple(source.value.shape), tuple(weight.shape))

    if records:
        # 只删除被这次替换淘汰的静态来源节点。全图 DCE 会误删没有返回值用途的
        # x.add_() 等原地操作，从而改变与本次转换无关的用户模型行为。
        obsolete = set().union(*(source.nodes for _, _, _, source in plans))
        for node in reversed(list(model.graph.nodes)):
            if node in obsolete and not node.users:
                model.graph.erase_node(node)
        for record in records:
            source = record["source_name"]
            if any(node.op == "get_attr" and node.target == source for node in model.graph.nodes):
                continue
            if _uses_owner(model, source):
                continue
            parent, _, leaf = source.rpartition(".")
            owner = model.get_submodule(parent) if parent else model
            if hasattr(owner, leaf):
                # 删除已替代且不再被图读取的旧属性，避免自动参数量化留下孤立或重复编码。
                delattr(owner, leaf)
        model.graph.lint()
        model.recompile()
        model._rx_static_matmul_rewrites = records
    return records


def normalize_static_matmuls(model):
    """Operate only on the owned QuantSim copy; preserve original module paths.

    静态矩阵的角色由 FX 数据来源决定，不由端口位宽或 requires_grad 推断。
    普通参数/缓冲区及静态视图受支持；复杂批量和共享可训练视图明确报错。
    """
    modules = list(model.named_modules())
    graphs = [module for _, module in modules if isinstance(module, GraphModule)]
    if not graphs:
        return []
    global_hooks = torch.nn.modules.module
    if (any(_has_hooks(module) for _, module in modules)
            or any(getattr(global_hooks, name, None) for name in
                   ('_global_forward_pre_hooks', '_global_forward_hooks',
                    '_global_backward_pre_hooks', '_global_backward_hooks'))):
        # 父模块/全局 hook 可能读取或更新子图源属性，无法由局部 FX 用户链证明无副作用。
        # 保守保持整个模型原状，也避免转换后旧属性消失或 hook 的输入角色改变。
        _logger.info('Static MatMul normalization skipped: model hooks require the original graph and attributes')
        return []
    mutable = _mutable_storages(graphs)
    parameters = list(model.named_parameters(remove_duplicate=False))
    trainable_keys = {_storage_key(value) for _, value in parameters if value.requires_grad}
    counts = {}
    for _, value in parameters + list(model.named_buffers(remove_duplicate=False)):
        key = _storage_key(value)
        counts[key] = counts.get(key, 0) + 1
    # 从整个模型检查共享存储，避免两个 FX 子图各自复制同一可训练权重。
    shared = {key for key in trainable_keys if counts[key] > 1}
    records = []
    for prefix, module in modules:
        if isinstance(module, GraphModule):
            for record in _normalize_graph(module, mutable, shared):
                item = dict(record)
                if prefix:
                    item['module_name'] = prefix + '.' + item['module_name']
                    item['source_name'] = prefix + '.' + item['source_name']
                records.append(item)
    return records
