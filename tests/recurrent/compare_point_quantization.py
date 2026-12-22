"""Small CPU formula experiment. No native modules or model files required."""

import torch


def qdq(x, scale, unsigned=False):
    lo, hi = (0, 255) if unsigned else (-128, 127)
    return (x / scale).round().clamp(lo, hi) * scale


def compare(kind):
    # Binary scales and small accumulators make the integer products exact in FP32.
    rng = torch.Generator().manual_seed(42)
    batch, hidden, steps = 4, 8, 32
    gates = 3 if kind == "GRU" else 4

    def sample(*shape):
        return torch.randn(*shape, generator=rng)

    x = sample(steps, batch, hidden) * 0.5
    h0 = sample(batch, hidden) * 0.25
    c0 = sample(batch, hidden) * 0.25

    def linear(input_scale):
        w = qdq(sample(gates * hidden, hidden) * 0.3, 1 / 128)
        b = qdq(sample(gates * hidden) * 0.1, 1 / 256)
        acc_scale = input_scale / 128
        aligned = (b / acc_scale).round() * acc_scale

        def apply(value):
            return qdq(value @ w.T + aligned, 1 / 64).chunk(gates, dim=-1)

        return apply

    ih, hh = linear(1 / 64), linear(1 / 128)

    def run(fixed, disable_input=False):
        # Only the update (GRU) or forget (LSTM) gate input can be disabled.
        def gate(a, b, *, candidate=False, selected=False):
            if selected and disable_input:
                pre = a + b
            elif fixed:
                pre = ((a * 32).round() + (b * 32).round()).clamp(-128, 127) / 32
            else:
                pre = qdq(a + b, 1 / 32)
            if candidate:
                return qdq(pre.tanh(), 1 / 128)
            return qdq(pre.sigmoid(), 1 / 256, unsigned=True)

        h = qdq(h0, 1 / 128)
        c = qdq(c0, 1 / 32)
        outputs = []
        for xt in x:
            a, b = ih(qdq(xt, 1 / 64)), hh(h)
            first = gate(a[0], b[0])
            second = gate(a[1], b[1], selected=True)
            if kind == "GRU":
                n = gate(a[2], first * b[2], candidate=True)
                # Candidate and hidden share a scale, and 1 is exactly representable.
                value = second * h + (1 - second) * n
            else:
                g = gate(a[2], b[2], candidate=True)
                o = gate(a[3], b[3])
                c = qdq(second * c + first * g, 1 / 32)
                value = o * qdq(c.tanh(), 1 / 128)
            h = qdq(value, 1 / 128)
            outputs.append(h)
        return torch.stack(outputs)

    fixed = run(True)
    mixed = run(False)
    off = run(False, disable_input=True)
    for label, left, right in (
        ("formula", fixed, mixed),
        ("one_point", mixed, off),
        ("combined", fixed, off),
    ):
        diff = (left - right).abs()
        assert torch.isfinite(diff).all()
        print(kind, label, f"MAE={diff.mean():.8f} max={diff.max():.8f}",
              f"changed={diff.count_nonzero()}/{diff.numel()}")


if __name__ == "__main__":
    for name in ("GRU", "LSTM"):
        compare(name)
