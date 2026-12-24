"""Check the actual denominator ports, including divisions masked downstream."""

import copy
import hashlib
from contextlib import contextmanager

import numpy as np
import onnx
import onnxruntime as ort

from aimet_common.rx_division import DivisionGuard as BaseDivisionGuard
from ..numerical_diagnostics import _replay, _suggest


def _probe(model, names, providers, options=None):
    # Keep the live QDQ bindings, but copy only boolean masks to the host.
    graph_model = copy.deepcopy(model)
    graph = graph_model.graph
    del graph.output[:]
    occupied = {v.name for v in (*graph.input, *graph.initializer)}
    occupied.update(k for n in graph.node for k in n.output)
    outputs = {}
    for i, name in enumerate(dict.fromkeys(names)):
        key = f"__rx_div_nonzero_{i}"
        while key in occupied:
            key += "_"
        graph.node.append(onnx.helper.make_node("Cast", [name], [key], to=onnx.TensorProto.BOOL))
        graph.output.append(onnx.helper.make_tensor_value_info(key, onnx.TensorProto.BOOL, None))
        outputs[name] = key
    session = ort.InferenceSession(graph_model.SerializeToString(), options, providers=providers)
    return session, outputs


class DivisionGuard(BaseDivisionGuard):
    """Compare nonzero masks by Div node and position on identical feeds."""

    @classmethod
    def create(cls, sim):
        model = getattr(sim, "_rx_normalized_model", None)
        if model is None:
            return None
        nodes = [n for n in model.graph.node if n.op_type == "Div" and not n.domain]
        return cls(sim, nodes) if nodes else None

    def __init__(self, sim, nodes):
        super().__init__(sim, "onnx")
        self.nodes = nodes
        runtime = {n.name: n for n in sim.model.model.graph.node if n.op_type == "Div" and not n.domain}
        self.ports = {n.name: runtime[n.name].input[1] for n in nodes}
        self.quantized = None
        self.reference = None

    @staticmethod
    def write_sample(stream, feed):
        for value in feed.values():
            np.save(stream, value, allow_pickle=False)
        return tuple(feed)

    @staticmethod
    def read_sample(stream, names):
        return {key: np.load(stream, allow_pickle=False) for key in names}

    def check(self, feed, batch, stage):
        if self.quantized is None:
            self.quantized = _probe(self.sim.model.model, self.ports.values(),
                                    self.sim.providers, self.sim._ort_session_options)
        session, names = self.quantized
        inputs = {k: np.asarray(v, order="C") for k, v in feed.items()}
        masks = _replay(session, inputs, names.values())
        zero = {name for name, key in names.items() if not masks[key].all()}
        if not zero:
            return

        if self.reference is None:
            self.reference = _probe(self.sim._rx_normalized_model,
                                    (n.input[1] for n in self.nodes), self.sim.providers)
        session, ref_names = self.reference
        candidates = [n for n in self.nodes if self.ports[n.name] in zero]
        reference = _replay(session, inputs, list(dict.fromkeys(ref_names[n.input[1]] for n in candidates)))
        for node in candidates:
            before = reference[ref_names[node.input[1]]]
            after = masks[names[self.ports[node.name]]]
            self.compare(node.name, node.input[1], before, after, batch, stage,
                         lambda: self._hint(node))

    def _hint(self, node):
        parent = next((n for n in self.sim._rx_normalized_model.graph.node
                       if node.input[1] in n.output), None)
        return _suggest([parent, node])

    @staticmethod
    def fingerprint(feed):
        # Callbacks may reuse the calibration arrays or change them in place.
        result = []
        for name, value in feed.items():
            array = np.asarray(value, order="C")
            result.append((name, array.shape, array.dtype.str, hashlib.sha256(array).digest()))
        return tuple(result)


def evaluation_check(sim):
    samples = getattr(sim, "_rx_division_samples", None)
    guard = samples.guard if samples is not None else DivisionGuard.create(sim)
    if guard is None:
        return None

    def check(feed, batch):
        if samples is None or guard.fingerprint(feed) not in samples.checked:
            guard.check(feed, batch, "evaluation")

    return check


class _RecordingSession:
    def __init__(self, session, samples):
        self.session = session
        self.samples = samples

    def __getattr__(self, name):
        return getattr(self.session, name)

    def run(self, output_names, input_feed, *args, **kwargs):
        self.samples.record(input_feed)
        return self.session.run(output_names, input_feed, *args, **kwargs)


@contextmanager
def record_feeds(sim, samples):
    if samples is None:
        yield
        return
    original = sim.session
    sim.session = _RecordingSession(original, samples)
    try:
        yield
    finally:
        sim.session = original
