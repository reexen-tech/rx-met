"""Compare full and mixed CUDA execution in the same rx-quant-env process."""
import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time

import torch
from quant_gru import QuantGRU
from quant_lstm import QuantLSTM
from aimet_torch import rx_quant


def models(cell, sample, path):
    kind = "GRU" if cell is QuantGRU else "LSTM"
    recipe = json.loads((Path(__file__).parents[2] / "examples/config/base_config.json").read_text())
    size = sample.size(-1)
    net = torch.nn.Sequential(cell(size, size, batch_first=True)).cuda().eval()
    result = []
    for output in (True, False):
        recipe[kind + "_config"] = {"operator_config": {"output": {"is_quantized": output}}}
        path.write_text(json.dumps(recipe))
        sim = rx_quant.QuantizationSimModel(net, sample.detach(), base_config_file=path)
        rx_quant.compute_encodings(sim, [sample.detach()], enable_po2=False)
        module = sim.model[0]
        if module._rx_disabled_points != (set() if output else {"output"}):
            raise RuntimeError("Unexpected point configuration")
        result.append(module)
    return result


def measure(pair, sample, training, repeats, iterations):
    times = [[], []]
    peaks = [[], []]
    for module in pair:
        module.train(training)

    with torch.set_grad_enabled(training):
        # Discard two warm-up rounds. Alternate order to reduce clock and load bias.
        for repeat in range(repeats + 2):
            for index in ((0, 1) if repeat % 2 else (1, 0)):
                module = pair[index]
                module.zero_grad(set_to_none=True)
                sample.grad = None
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start_bytes = torch.cuda.memory_allocated()
                start = time.perf_counter()
                for _ in range(iterations):
                    if training:
                        module.zero_grad(set_to_none=True)
                        sample.grad = None
                        module(sample)[0].sum().backward()
                    else:
                        module(sample)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000 / iterations
                if repeat >= 2:
                    times[index].append(elapsed)
                    peaks[index].append(torch.cuda.max_memory_allocated() - start_bytes)
    full, mixed = map(statistics.median, times)
    return dict(full_ms=full, mixed_ms=mixed, ratio=mixed / full,
                full_peak_bytes=max(peaks[0]), mixed_peak_bytes=max(peaks[1]),
                full_samples_ms=times[0], mixed_samples_ms=times[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, action="append", metavar=("B", "T", "H"))
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-ratio", type=float, help="Fail if mixed/full median exceeds this value")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if min(args.repeats, args.iterations) < 1:
        parser.error("repeats and iterations must be positive")
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__)
    failed = False
    with tempfile.TemporaryDirectory() as directory:
        for shape in args.shape or [(8, 32, 32), (1, 1, 64), (16, 128, 128)]:
            for cell in (QuantGRU, QuantLSTM):
                sample = torch.randn(*shape, device="cuda", requires_grad=True)
                pair = models(cell, sample, Path(directory) / "recipe.json")
                for training in (False, True):
                    record = measure(pair, sample, training, args.repeats, args.iterations)
                    print(json.dumps(dict(layer=cell.__name__, shape=shape, training=training, **record)),
                          flush=True)
                    if args.max_ratio is not None and record["ratio"] > args.max_ratio:
                        failed = True
    if failed:
        raise SystemExit("Mixed CUDA median exceeded --max-ratio")


if __name__ == "__main__":
    main()
