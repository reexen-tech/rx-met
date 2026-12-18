"""Shared activation grids under partial imports, native fan-out and training."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from quant_gru import QuantGRU
from quant_lstm import QuantLSTM

from aimet_torch import rx_quant as tq
from aimet_torch.staged_quantization_utils import load_quantizer_encodings, save_quantizer_encodings
from tests.support.paths import REPO_ROOT


class Consumers(nn.Module):
    def __init__(self, cell=None, state=None):
        super().__init__()
        self.source = cell(2, 2, batch_first=True) if cell else nn.ReLU()
        self.left = nn.ReLU()
        self.right = nn.ReLU()
        self.state = state

    def forward(self, x):
        y = self.source(x)
        if isinstance(y, tuple):
            y, states = y
            if self.state is not None:
                y = states[self.state] if isinstance(states, tuple) else states
        return self.left(y), self.right(y)


class GridGroupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "stage.json"
        self.config = self.path.with_name("base.json")
        self.recipe = json.loads((REPO_ROOT / "examples/config/base_config.json").read_text())
        self.recipe["op_group"]["VE"]["is_quantized"] = True
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.x = torch.linspace(-1.8, 2.2, 16, device=device).reshape(2, 4, 2)

    def sim(self, model):
        self.config.write_text(json.dumps(self.recipe))
        return tq.QuantizationSimModel(model.eval().to(self.x.device), self.x, base_config_file=self.config)

    def calibrate(self, sim):
        tq.compute_encodings(sim, [self.x], enable_po2=False, align_bias_scale=False)

    def lock(self, q):
        bound = self.x.new_full(q.shape, 5.)
        q.set_range(-bound, bound)
        q.allow_overwrite(False)
        return q.get_scale().detach().clone()

    def test_partial_input_load_survives_sharing_with_unloaded_producer(self):
        donor = self.sim(Consumers())
        self.calibrate(donor)
        key = "left.input_quantizers.0"
        record = save_quantizer_encodings(donor.model, str(self.path))[key]
        for calibrated in (False, True):
            for overwrite in (False, True, None):
                with self.subTest(calibrated=calibrated, overwrite=overwrite):
                    target = self.sim(Consumers())
                    if calibrated:
                        tq.compute_encodings(target, [self.x / 10], enable_po2=False, align_bias_scale=False)
                    m = target.model
                    self.path.write_text(json.dumps({key: record}))
                    stats = load_quantizer_encodings(m, str(self.path), allow_overwrite=overwrite)
                    self.assertEqual(stats["loaded"], 1)
                    grid = m.left.input_quantizers[0]
                    self.assertTrue(grid.is_initialized())
                    self.assertIs(grid, m.source.output_quantizers[0])
                    self.assertIs(grid, m.right.input_quantizers[0])
                    self.assertEqual(grid.get_scale().item(), record["scale"])
                    self.assertEqual(all(grid._is_overwrite_allowed.values()), overwrite is not False)
                    saved = save_quantizer_encodings(m, str(self.path))
                    self.assertEqual(saved[key], record)

    def test_partial_input_load_updates_unlocked_native_boundary(self):
        for cell in (QuantGRU, QuantLSTM):
            with self.subTest(cell=cell):
                sim = self.sim(Consumers(cell))
                self.calibrate(sim)
                m = sim.model
                key = "left.input_quantizers.0"
                record = save_quantizer_encodings(m, str(self.path))[key]
                for field in ("scale", "min", "max"):
                    record[field] *= 2
                self.path.write_text(json.dumps({key: record}))
                load_quantizer_encodings(m, str(self.path), allow_overwrite=True)
                saved = save_quantizer_encodings(m, str(self.path))
                self.assertEqual(saved[key]["scale"], record["scale"])
                self.assertEqual(saved["right.input_quantizers.0"]["scale"], record["scale"])
                native = saved["activation_encodings"]["source"]["output"]["0"]
                self.assertEqual(native["scale"], record["scale"])

    def test_conflicting_unlocked_checkpoint_ports_do_not_mutate_model(self):
        sim = self.sim(Consumers())
        self.calibrate(sim)
        m = sim.model
        before = save_quantizer_encodings(m, str(self.path))
        keys = ["left.input_quantizers.0", "right.input_quantizers.0"]
        records = {k: dict(before[k]) for k in keys}
        for field in ("scale", "min", "max"):
            records[keys[1]][field] *= 2
        self.path.write_text(json.dumps(records))
        with self.assertRaisesRegex(ValueError, "channel 0"):
            load_quantizer_encodings(m, str(self.path), allow_overwrite=True)
        self.assertEqual(save_quantizer_encodings(m, str(self.path)), before)

    def test_partial_conflict_preserves_aliases_and_parameters(self):
        for cell in (None, QuantGRU, QuantLSTM):
            with self.subTest(cell=cell):
                s = self.sim(Consumers(cell))
                self.calibrate(s)
                m = s.model
                old = save_quantizer_encodings(m, str(self.path))
                before = m(self.x)
                q = m.left.input_quantizers[0]
                flags = q._is_overwrite_allowed.copy()
                data = json.loads(self.path.read_text())
                if not cell:
                    del data["source.output_quantizers.0"]
                for field in ("scale", "min", "max"):
                    data["right.input_quantizers.0"][field] *= 2
                self.path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    load_quantizer_encodings(m, str(self.path))
                self.assertIs(m.left.input_quantizers[0], q)
                self.assertEqual(flags, q._is_overwrite_allowed)
                self.assertEqual(old, save_quantizer_encodings(m, str(self.path)))
                torch.testing.assert_close(before, m(self.x), rtol=0, atol=0)

    def test_native_output_and_state_groups(self):
        for cell, state in ((QuantGRU, None), (QuantLSTM, None), (QuantGRU, 0),
                            (QuantLSTM, 0), (QuantLSTM, 1)):
            with self.subTest(cell=cell, state=state):
                s = self.sim(Consumers(cell, state))
                expected = self.lock(s.model.left.input_quantizers[0])
                self.calibrate(s)
                saved = save_quantizer_encodings(s.model, str(self.path))
                record = saved["activation_encodings"]["source"]
                point = (record["internal_ops"]["cell_state"]["output"][0]
                         if state == 1 else record["output"]["0"])
                self.assertEqual(expected.item(), point["scale"])
                self.assertEqual(expected.item(), saved["right.input_quantizers.0"]["scale"])

    def test_bidirectional_common_input(self):
        for cell in (QuantGRU, QuantLSTM):
            with self.subTest(cell=cell):
                s = self.sim(nn.Sequential(nn.ReLU(), cell(2, 2, batch_first=True, bidirectional=True)))
                scale = self.lock(s.model[0].output_quantizers[0])
                self.calibrate(s)
                rec = save_quantizer_encodings(s.model, str(self.path))["activation_encodings"]["1"]
                self.assertEqual(scale.item(), rec["input"]["0"]["scale"])
                self.assertIn("internal_ops_reverse", rec)
                if "input" in rec["internal_ops_reverse"]:
                    self.assertEqual(scale.item(), rec["internal_ops_reverse"]["input"]["output"][0]["scale"])

    def test_partial_load_keeps_unrelated_parameters_and_rejects_locked_overwrite(self):
        s = self.sim(Consumers())
        self.calibrate(s)
        m = s.model
        saved = save_quantizer_encodings(m, str(self.path))
        other = m.right.output_quantizers[0]
        key = "left.output_quantizers.0"
        record = saved[key]
        self.path.write_text(json.dumps({key: record}))
        load_quantizer_encodings(m, str(self.path))
        self.assertIs(other, m.right.output_quantizers[0])
        locked = m.left.output_quantizers[0]
        self.path.write_text("{}")
        load_quantizer_encodings(m, str(self.path))
        self.assertIs(locked, m.left.output_quantizers[0])
        for field in ("scale", "min", "max"):
            record[field] *= 2
        self.path.write_text(json.dumps({key: record}))
        with self.assertRaisesRegex(ValueError, "channel 0"):
            load_quantizer_encodings(m, str(self.path))
        self.assertIs(locked, m.left.output_quantizers[0])

    def test_locked_qat_and_unlock(self):
        s = self.sim(Consumers())
        self.calibrate(s)
        m = s.model.train()
        saved = save_quantizer_encodings(m, str(self.path))
        load_quantizer_encodings(m, str(self.path))
        opt = torch.optim.SGD(m.parameters(), lr=.01, weight_decay=.1)
        sum(y.sum() for y in m((self.x * 3).requires_grad_())).backward()
        opt.step()
        self.assertEqual(saved, save_quantizer_encodings(m, str(self.path)))
        load_quantizer_encodings(m, str(self.path), allow_overwrite=True)
        self.assertTrue(m.source.output_quantizers[0].scale.requires_grad)

    def test_channel_preserving_transpose(self):
        class Transpose(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.ReLU()
                self.b = nn.ReLU()

            def forward(self, x):
                return self.b(self.a(x).transpose(0, 1))

        self.recipe["defaults"]["activations"].update(
            input_per_channel_quantization=True, output_per_channel_quantization=True)
        s = self.sim(Transpose())
        expected = self.lock(s.model.b.input_quantizers[0])
        self.calibrate(s)
        self.assertTrue(torch.equal(expected, s.model.a.output_quantizers[0].get_scale()))
