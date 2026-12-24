"""Division checks shared by RX PTQ frontends.

Frontends record calibration inputs and collect boolean nonzero masks at the
actual denominator ports. All comparisons use the same input and positions.
"""

from contextlib import contextmanager, nullcontext
from tempfile import SpooledTemporaryFile

import numpy as np

from .run_context import active_run, get_logger


class DivisionGuard:
    def __init__(self, sim, frontend):
        self.sim = sim
        self.log = get_logger(f"{frontend}.division")
        # A workflow may evaluate a freshly reloaded model in the same run.
        run = active_run()
        self.warned = set() if run is None else run.__dict__.setdefault("_rx_warned_divisions", set())

    def observe_validation(self):
        """Frontends with a dedicated dataset evaluator check feeds there."""
        return nullcontext()

    def compare(self, name, denominator, before, after, batch, stage, hint):
        """Compare nonzero masks. Repeated warnings never suppress a new zero."""
        if before.shape != after.shape:
            self.sim._rx_calibration_incomplete = True
            raise ValueError(f"{name} (Div) 分母形状不一致：{before.shape} / {after.shape}")
        zeros = after.size - np.count_nonzero(after)
        if not zeros:
            return
        lost = np.count_nonzero(before & ~after)
        detail = (f"(stage={stage}, batch={batch}) node={name} (Div), "
                  f"分母 {name}.input[1]={denominator}, "
                  f"new_denominator_zeros={lost}, denominator_zeros={zeros}。")
        if lost:
            self.sim._rx_calibration_incomplete = True
            raise ValueError(f"量化引入除零 {detail}浮点分母在这些位置非零，请检查分母及上游的量化配置。"
                             + hint())
        if name not in self.warned:
            self.warned.add(name)
            self.log.warning("浮点模型中已存在除零 %s请确认这些位置的除零是否符合模型设计。", detail)


class _Samples:
    def __init__(self, stream, guard):
        self.stream = stream
        self.guard = guard
        self.entries = []
        self.checked = set()

    def record(self, feed):
        self.entries.append(self.guard.write_sample(self.stream, feed))

    def validate(self, stage, *, remember=False):
        self.checked.clear()
        self.stream.seek(0)
        for batch, entry in enumerate(self.entries):
            feed = self.guard.read_sample(self.stream, entry)
            self.guard.check(feed, batch, stage)
            if remember and hasattr(self.guard, "fingerprint"):
                self.checked.add(self.guard.fingerprint(feed))


@contextmanager
def calibration_samples(sim, guard_type, *, whole_model=False):
    # Nested QuantSim calibration only collects feeds. Whole-model checks
    # must run after synchronization and bias alignment at each stage.
    active = getattr(sim, "_rx_division_samples", None)
    if active is not None:
        yield active
        return
    guard = guard_type.create(sim) if guard_type is not None else None
    if guard is None:
        yield None
        return
    with SpooledTemporaryFile(max_size=64 << 20) as stream:
        samples = _Samples(stream, guard)
        sim._rx_division_samples = samples
        try:
            yield samples
            if not whole_model:
                samples.validate("ptq")
                sim._rx_calibration_incomplete = False
        finally:
            del sim._rx_division_samples
