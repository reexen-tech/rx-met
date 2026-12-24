"""Collect PyTorch Divide denominators for the shared RX PTQ checks."""

from contextlib import ExitStack, contextmanager
from functools import partial
from io import BytesIO

import torch
from torch.utils import _pytree

from aimet_common.rx_division import DivisionGuard as BaseDivisionGuard, calibration_samples
from . import utils
from ._base.nn.modules.custom import Divide
from .native_recurrent import named_native_recurrent
from .rx_rules import calibration
from .v2.quantization.base import QuantizerBase


class _Denominators(torch.overrides.TorchFunctionMode):
    """Observe actual torch.div calls, excluding the quantizers' own arithmetic."""

    def __init__(self, functional_names):
        super().__init__()
        self.functional = iter(functional_names)
        self.scopes = []
        self.masks = []

    def enter(self, name, module, args):
        self.scopes.append(name)

    def leave(self, module, args, output):
        self.scopes.pop()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.div, torch.divide, torch.true_divide, torch.Tensor.div,
                    torch.Tensor.divide, torch.Tensor.true_divide):
            name = self.scopes[-1] if self.scopes else next(self.functional, None)
            if name is not None:
                denominator = args[1] if len(args) > 1 else kwargs["other"]
                self.masks.append((name, torch.as_tensor(denominator).ne(0).detach()))
        return func(*args, **kwargs)


def _collect(model, feed, functional_names):
    args, kwargs = feed
    mode = _Denominators(functional_names)
    with ExitStack() as stack:
        for name, module in model.named_modules():
            if isinstance(module, (Divide, QuantizerBase)):
                scope = name if isinstance(module, Divide) else None
                stack.enter_context(module.register_forward_pre_hook(partial(mode.enter, scope)))
                stack.enter_context(module.register_forward_hook(mode.leave))
        with mode:
            model(*args, **kwargs)
    return [(name, mask.cpu().numpy()) for name, mask in mode.masks]


class DivisionGuard(BaseDivisionGuard):
    @classmethod
    def create(cls, sim):
        graph = getattr(sim, "connected_graph", None)
        ops = graph.get_all_ops().values() if graph is not None else ()
        functional = [op.name for op in ops if op.type == "Div" and op.get_module() is None]
        if functional or any(isinstance(module, Divide) for module in sim.model.modules()):
            return cls(sim, functional)
        return None

    def __init__(self, sim, functional):
        self.functional = functional
        super().__init__(sim, "torch")
        self.reference = None

    @staticmethod
    def write_sample(stream, feed):
        # Each archive is independent, including tensor dtype and device.
        with BytesIO() as buffer:
            torch.save(feed, buffer)
            return stream.write(buffer.getbuffer())

    @staticmethod
    def read_sample(stream, size):
        return torch.load(BytesIO(stream.read(size)), weights_only=True)

    @torch.no_grad()
    def check(self, feed, batch, stage):
        model = self.sim.model
        devices = {t.device.index for t in _pytree.tree_leaves(feed)
                   if isinstance(t, torch.Tensor) and t.is_cuda}
        with utils.in_eval_mode(model), torch.random.fork_rng(devices=devices):
            # Keep the reference input intact even for in-place operations.
            quantized = _collect(model, _pytree.tree_map_only(torch.Tensor, torch.clone, feed),
                                 self.functional)
        if all(mask.all() for _, mask in quantized):
            return

        if self.reference is None:
            self.reference = self.sim.get_original_model(model, qdq_weights=False).eval()
            for _, module, _ in named_native_recurrent(self.reference):
                module.use_quantization = False

        # Suppress RX floating-port rounding only on the floating reference.
        with torch.random.fork_rng(devices=devices), calibration():
            original = _collect(self.reference, feed, self.functional)
        if [name for name, _ in original] != [name for name, _ in quantized]:
            self.sim._rx_calibration_incomplete = True
            raise ValueError("浮点模型与量化模型的 Divide 调用顺序不同，无法逐位置检查分母。")
        for (name, before), (_, after) in zip(original, quantized):
            self.compare(name, "other", before, after, batch, stage,
                         lambda: "请检查该 Divide 的输入量化及上游节点的输出量化。")


@contextmanager
def record_feeds(sim):
    with calibration_samples(sim, DivisionGuard) as samples:
        if samples is None:
            yield
            return

        def record(_module, args, kwargs):
            samples.record((args, kwargs))

        with sim.model.register_forward_pre_hook(record, with_kwargs=True):
            yield
