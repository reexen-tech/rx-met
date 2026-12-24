"""Collect PyTorch Divide denominators for the shared RX PTQ checks."""

from contextlib import ExitStack, contextmanager
from functools import partial
from io import BytesIO
from weakref import WeakValueDictionary

import torch
from torch.utils import _pytree

from aimet_common.rx_division import DivisionGuard as BaseDivisionGuard, calibration_samples
from . import utils
from ._base.nn.modules.custom import Divide
from .native_recurrent import named_native_recurrent
from .rx_rules import calibration
from .v2.quantization.base import QuantizerBase


# The public nn.compute_encodings context receives just the root module.
# Keep the owner out of the module's state and avoid retaining either object.
_owners = WeakValueDictionary()


def register_sim(sim):
    _owners[id(sim.model)] = sim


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


@contextmanager
def _capture(model, functional_names):
    mode = _Denominators(functional_names)
    with ExitStack() as stack:
        for name, module in model.named_modules():
            if isinstance(module, (Divide, QuantizerBase)):
                scope = name if isinstance(module, Divide) else None
                stack.enter_context(module.register_forward_pre_hook(partial(mode.enter, scope)))
                stack.enter_context(module.register_forward_hook(mode.leave))
        with mode:
            yield mode.masks


def _collect(model, feed, functional_names):
    args, kwargs = feed
    with _capture(model, functional_names) as masks:
        model(*args, **kwargs)
    return masks


def _devices(feed):
    return {t.device.index for t in _pytree.tree_leaves(feed)
            if isinstance(t, torch.Tensor) and t.is_cuda}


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
        with utils.in_eval_mode(model), torch.random.fork_rng(devices=_devices(feed)):
            # Keep the reference input intact even for in-place operations.
            quantized = _collect(model, _pytree.tree_map_only(torch.Tensor, torch.clone, feed),
                                 self.functional)
        self._compare(feed, quantized, batch, stage)

    @contextmanager
    def observe_validation(self):
        """Observe callback forwards in place, without replaying the quantized model."""
        model = self.sim.model
        batch = 0
        with ExitStack() as capture:
            def start(module, args, kwargs):
                nonlocal feed, masks
                if module is model:
                    feed = _pytree.tree_map_only(torch.Tensor, lambda x: x.detach().clone(), (args, kwargs))
                    masks = capture.enter_context(_capture(model, self.functional))

            def finish(module, _args, output):
                nonlocal batch
                if module is model:
                    capture.close()
                    if output is not None:
                        self._compare(feed, masks, batch, "evaluation")
                        batch += 1

            feed = masks = None
            with (model.register_forward_pre_hook(start, with_kwargs=True),
                  model.register_forward_hook(finish, always_call=True)):
                yield

    @torch.no_grad()
    def _compare(self, feed, quantized, batch, stage):
        if all(mask.all() for _, mask in quantized):
            return

        if self.reference is None:
            self.reference = self.sim.get_original_model(self.sim.model, qdq_weights=False).eval()
            for _, module, _ in named_native_recurrent(self.reference):
                module.use_quantization = False

        # Suppress RX floating-port rounding only on the floating reference.
        with torch.random.fork_rng(devices=_devices(feed)), calibration():
            original = _collect(self.reference, feed, self.functional)
        if [name for name, _ in original] != [name for name, _ in quantized]:
            self.sim._rx_calibration_incomplete = True
            raise ValueError("浮点模型与量化模型的 Divide 调用顺序不同，无法逐位置检查分母。")
        for (name, before), (_, after) in zip(original, quantized):
            self.compare(name, "other", before.cpu().numpy(), after.cpu().numpy(), batch, stage,
                         lambda: "请检查该 Divide 的输入量化及上游节点的输出量化。")


@contextmanager
def record_feeds(model):
    sim = _owners.get(id(model))
    if sim is None or sim.model is not model:
        yield
        return
    with calibration_samples(sim, DivisionGuard) as samples:
        if samples is None:
            yield
            return

        def record(_module, args, kwargs):
            samples.record((args, kwargs))

        with model.register_forward_pre_hook(record, with_kwargs=True):
            yield
