"""Dataset inference and prepared-label loading for ONNX PTQ evaluation."""

import json
from pathlib import Path

from aimet_common.evaluation import classification_accuracy, compare_output_batches, compare_outputs
from .calibration import inspect_model_input_dtypes, inspect_model_inputs, iter_calibration_feeds
from .execution import ptq_execution_providers
from .division import evaluation_check


def load_onnx_validation_inputs(model, directory, *, labels=None):
    directory = Path(directory)
    feeds = list(iter_calibration_feeds(directory, inspect_model_inputs(model),
        input_dtypes=inspect_model_input_dtypes(model)))
    manifest_path = directory.parent / 'manifest.json'
    if labels is None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if 'val_files' in manifest:
            if 'val_labels' not in manifest:
                raise ValueError('Validation manifest has val_files but is missing val_labels')
            files, targets = manifest['val_files'], manifest['val_labels']
            if len(files) != len(targets) or len(set(files)) != len(files):
                raise ValueError('Validation manifest file/label counts are inconsistent')
            actual = sorted(directory.glob('*.npz')) or sorted(directory.glob('*.npy'))
            if {path.name for path in actual} != set(files):
                raise ValueError('Validation files differ from the prepared manifest')
            by_name = dict(zip(files, targets))
            labels = [by_name[path.name] for path in actual]
    return feeds, labels


def evaluate_onnx_dataset(source, feeds, *, reference=None, labels=None,
                          providers=('CPUExecutionProvider',)):
    """Reuse one session for every feed, returning outputs and dataset metrics."""
    if hasattr(source, 'session'):
        session = source.session
    elif hasattr(source, 'run'):
        session = source
    else:
        import onnxruntime as ort
        session = ort.InferenceSession(str(source), providers=ptq_execution_providers(providers))
    check_divisions = evaluation_check(source)
    outputs = []
    for feed in feeds:
        if check_divisions is not None:
            check_divisions(feed, len(outputs))
        values = session.run(None, feed)
        try:
            compare_outputs(values, values)
        except ValueError as exc:
            import numpy as np
            from ..numerical_diagnostics import trace_nonfinite
            index = next((i for i, x in enumerate(values) if not np.isfinite(x).all()), None)
            if index is None:
                raise
            try:
                detail = trace_nonfinite(source, session, feed, index)
            except Exception as trace_error:
                detail = f"diagnostic replay failed: {trace_error}"
            raise ValueError(f"{exc} (batch={len(outputs)}) {detail}") from exc
        outputs.append(values)
    if not outputs:
        raise ValueError('Evaluation dataset is empty')
    report = {'feed_count': len(outputs)}
    if reference is not None:
        report['comparison'] = compare_output_batches(reference, outputs)
    if labels is not None:
        report.update(classification_accuracy(outputs, labels))
    return outputs, report
