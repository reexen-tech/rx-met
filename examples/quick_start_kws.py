"""
PyTorch 量化脚本参考实现：用 RX-MET 量化 kws_streaming 的 att_mh_rnn 关键词分类器。

编写自己的脚本时，先读 _run_kws()。浮点训练结束后，_create_kws_sim() 用基础配置和可选的
节点覆盖创建 QuantizationSimModel，再由 compute_encodings() 校准所有启用的量化器。
示例演示累加器 bias 对齐、Power-of-2 转换和 QAT 微调，保存主权重、导出
ONNX 和配套编码 JSON，并重建 QuantSim 加载权重和编码、评估任务精度。已有浮点检查点、
只做 PTQ 时，读 _run_kws_ptq()。源码仓库中的 docs/guides/pytorch.md 提供自有模型的接入模板。

接入自己的模型时，对照以下实现替换项目代码：
    * 模型与权重：将 _new_model() 和检查点读写替换为自己的浮点模型与权重格式。
      examples/common/kws_model.py 的 prepare_model() 和 configure_attention_quantizers() 为 KWS 注意力层
      保留显式运算并共享编码；按自己的图结构设置。
    * 数据与输入：build_dataloaders() 提供训练、校准和评估数据。FeatureLoader 用
      外置的浮点 SpeechFeatures 将波形 [B, 16000] 转为分类器输入 [B, 49, 20] MFCC。
      为自己的模型提供实际推理前处理后的代表性样本，dummy_input、校准前向与
      ONNX 导出应采用相同的输入格式。此例校准取自关闭随机增强的训练集。
    * 训练与验证：qat_finetune() 在 sim.model 上计算分类损失，evaluate() 比较分类
      准确率。按任务替换训练循环、损失和指标，再比较各量化阶段的任务精度。

本例按 google-research/kws_streaming/models/att_mh_rnn.py 搭建卷积、两层双向
QuantGRU 或 QuantLSTM（每方向 128 单元）、四头注意力和分类层。Speech Commands
v0.02 使用 12 类（10 个关键词、_silence_、_unknown_），按文件名 hash 划分样本，
验证集和测试集各占 10%。训练增强包括时间偏移、背景噪声和时间拉伸。

复现 KWS 示例时，在宿主机将 Speech Commands v0.02 解压到挂载的数据目录，使其在容器内
对应 /datasets/speech_commands_v0.02/。在 RX-MET CUDA 容器的工作目录运行：

    cd /workspace
    python3 examples/quick_start_kws.py --base-config examples/config/base_config.json --rnn-type gru

将 --rnn-type 改为 lstm 即可运行 LSTM 示例。两种模式都需要用 --base-config 指定基础配置，
仅在指定 --node-override-config 时加载节点覆盖。
默认浮点训练与 QAT 各 1 epoch。输出写入当前目录下的
output/quick_start_kws/gru/ 或 lstm/。运行条件与产物说明见 examples/README.md。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for path in (_ROOT, _SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from itertools import islice

from aimet_torch.rx_quant import (
    QuantizationSimModel,
    compute_encodings,
    export_onnx_json,
)
from aimet_torch.staged_quantization_utils import load_quantizer_encodings
from aimet_torch.utils_rx import freeze_quantizer_parameters, set_train_mode_freeze_bn
from aimet_common.evaluation import classification_accuracy, verify_reloaded_outputs
from aimet_common.run_context import execution
from aimet_common.rx_config import read_document
from examples.common.kws_data import (
    FEATURE_SHAPE,
    LABELS,
    N_FRAMES,
    N_MFCC,
    SAMPLE_RATE,
    SEED,
    SpeechCommandsKWS,
    SpeechFeatures,
    TARGET_LEN,
    WANTED_WORDS,
    extract_mfcc_feeds,
    load_ptq_feeds,
    make_speech_features,
    set_seed,
    which_set,
)
from examples.common.kws_model import (
    AttentionHead,
    AttMHRNN,
    ConvActBN,
    LinearAsConv2d,
    configure_attention_quantizers,
    load_checkpoint,
    make_model,
    prepare_model,
    save_checkpoint,
)
from quant_gru import QuantGRU
from quant_lstm import QuantLSTM


DEVICE = torch.device("cuda")
DATA_ROOT = "/datasets/speech_commands_v0.02"

# 训练：quick_start 用 1 epoch 跑通流程；完整 kws 是分阶段 step（如 10k+10k+10k）
BATCH_SIZE = 64
NUM_WORKERS = 4
FP_EPOCHS = 1
QAT_EPOCHS = 1
FP_LR = 5e-4          # kws_streaming --learning_rate 第一段
QAT_LR = 1e-4

MAX_CALIB_BATCHES = 100

OUTPUT_DIR = Path.cwd() / "output" / "quick_start_kws"


# ============================================================================
# 数据加载
# ============================================================================
def worker_init_fn(worker_id: int) -> None:
    """用全局种子和 worker 编号初始化各进程的随机增强状态。"""
    seed = SEED + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collate(batch):
    """把逐条波形和类别索引分别堆叠成批输入与批标签。"""
    xs, ys = zip(*batch)
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def build_dataloaders(root: str):
    """返回训练、验证、测试和校准加载器，校准使用关闭增强的训练样本。"""
    train_ds = SpeechCommandsKWS(root, split="train")
    test_ds = SpeechCommandsKWS(root, split="test")
    val_ds = SpeechCommandsKWS(root, split="val")
    # 校准只使用训练集，关闭随机数据增强；测试集仅用于阶段评估。
    calib_ds = SpeechCommandsKWS(root, split="train")
    calib_ds.train_mode = False

    g_train = torch.Generator()
    g_train.manual_seed(SEED)
    g_calib = torch.Generator()
    g_calib.manual_seed(SEED)

    def _make(ds, *, shuffle, generator=None, drop_last=False):
        """复用批大小和 worker 配置，按各阶段需要选择顺序和尾批处理。"""
        return DataLoader(
            ds,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            collate_fn=collate,
            drop_last=drop_last,
            worker_init_fn=worker_init_fn,
            generator=generator,
        )

    print(
        f"kws_streaming 12 类划分  train={len(train_ds)}  val={len(val_ds)}  "
        f"test={len(test_ds)}  labels={list(LABELS)}"
    )
    return {
        "train": _make(train_ds, shuffle=True, generator=g_train, drop_last=True),
        "test": _make(test_ds, shuffle=False),
        "val": _make(val_ds, shuffle=False),
        "calib": _make(calib_ds, shuffle=True, generator=g_calib),
    }


class FeatureLoader:
    """Adapt waveform batches while keeping the frontend outside the core."""

    def __init__(self, loader, speech_features):
        self.loader = loader
        self.speech_features = speech_features

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        """在前端设备上无梯度地提取 MFCC，逐批返回特征和对应标签。"""
        device = next(self.speech_features.buffers()).device
        for waveform, labels in self.loader:
            with torch.no_grad():
                features = self.speech_features(waveform.to(device)).detach()
            yield features, labels


# ============================================================================
# 通用工具
# ============================================================================
def evaluate(model, loader, device, *, outputs=None) -> float:
    """计算 Top-1 准确率，按需保留各批次得分供重载校验。"""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch, (inputs, labels) in enumerate(loader):
            inputs, labels = inputs.to(device), labels.to(device)
            scores = model(inputs)
            if not torch.isfinite(scores).all():
                raise ValueError(f"KWS 输出含 NaN 或 Inf (batch={batch})")
            if outputs is not None:
                outputs.append([scores.detach().cpu().numpy().copy()])
            preds = scores.max(1).indices
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()
    return correct / total if total else 0.0


# ============================================================================
# 训练循环
# ============================================================================
def train_floating_point(model, train_loader, test_loader, device,
                         save_path, rnn_type: str,
                         epochs: int = FP_EPOCHS, lr: float = FP_LR,
                         speech_features=None) -> float:
    """训练并保存浮点模型，从检查点恢复后测量后续量化对比所需的基线精度。"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    loss_fn = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-8)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, batch_idx = 0.0, 0
        pbar = tqdm(train_loader, desc=f"FP Epoch {epoch}/{epochs}")
        for batch_idx, (x, y) in enumerate(pbar, 1):
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optim.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{running_loss / batch_idx:.4f}")
        print(f"[FP] Epoch {epoch}/{epochs} - Loss: {running_loss / max(batch_idx, 1):.4f}")
        save_checkpoint(model, save_path, rnn_type, speech_features=speech_features)

    load_checkpoint(model, save_path, rnn_type, device, speech_features=speech_features)
    return evaluate(model, test_loader, device)


def qat_finetune(sim, train_loader, device,
                 epochs: int = QAT_EPOCHS, lr: float = QAT_LR) -> None:
    """在量化仿真下微调仍可训练的参数，并沿用 BatchNorm 的运行统计。"""
    optim = torch.optim.Adam(
        [p for p in sim.model.parameters() if p.requires_grad], lr=lr, eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        # 微调时沿用 BatchNorm 的运行均值和方差，避免重新估计统计量影响已有编码。
        set_train_mode_freeze_bn(sim.model)
        running_loss, valid = 0.0, 0
        pbar = tqdm(train_loader, desc=f"QAT Epoch {epoch}/{epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            loss = loss_fn(sim.model(x), y)
            loss.backward()
            optim.step()
            running_loss += loss.item()
            valid += 1
            pbar.set_postfix(
                loss=f"{running_loss / valid:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )
        print(
            f"[QAT] Epoch {epoch}/{epochs} - Loss: {running_loss / max(valid, 1):.4f}, "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )
        scheduler.step()


def print_accuracy_summary(fp_acc, ptq_acc, po2_acc, qat_acc, reload_acc):
    """汇总各阶段的准确率，并以 QAT 结果为对照显示重载精度差。"""
    print("\n" + "=" * 70)
    print("精度汇总")
    print("=" * 70)
    print(f"  浮点模型精度:           {fp_acc * 100:.2f}%")
    print(f"  PTQ 量化精度:           {ptq_acc * 100:.2f}%")
    if po2_acc is not None:
        print(f"  Power-of-2 量化精度:    {po2_acc * 100:.2f}%")
    print(f"  QAT 微调后精度:         {qat_acc * 100:.2f}%")
    print(
        f"  重新加载后精度:         {reload_acc * 100:.2f}%  "
        f"(差距 {abs(qat_acc - reload_acc) * 100:.3f}%)"
    )
    print("=" * 70)



def _new_model(rnn_type: str = "gru") -> AttMHRNN:
    """使用本次运行选定的设备创建 KWS 分类器。"""
    return make_model(rnn_type, DEVICE)


def parse_args(argv=None):
    """读取 KWS 示例选项，并校验设备、PTQ 检查点和样本限制的用法。"""
    parser = argparse.ArgumentParser(
        description="使用 Speech Commands 演示 GRU / LSTM 的浮点训练、PTQ、Po2、QAT、导出和恢复。"
    )
    parser.add_argument("--rnn-type", "--rnn_type", choices=("gru", "lstm"), default="gru",
                        help="循环算子类型（默认 gru）；其余量化步骤相同")
    parser.add_argument("--data-dir", type=Path, default=Path(DATA_ROOT),
                        help="Speech Commands v0.02 目录（默认 /datasets/speech_commands_v0.02）")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="输出根目录；默认当前目录下的 output/quick_start_kws，自动追加 gru/ 或 lstm/")
    parser.add_argument("--base-config", "--config-file", type=Path, required=True,
                        help="基础量化配置 JSON1（必填）")
    parser.add_argument("--node-override-config", "--quant-config", dest="node_overrides", type=Path,
                        help="节点级量化覆盖 JSON2（可选，省略时只使用 JSON1）")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--ptq-only", action="store_true",
                        help="加载浮点检查点，执行校准、可选 Po2、导出和恢复；不训练")
    parser.add_argument("--fp-checkpoint", type=Path,
                        help="PTQ 输入的浮点检查点；完整训练时指定浮点检查点的保存路径")
    parser.add_argument("--calib-dir", type=Path, help="复用 batch-1 的 input NPY/NPZ 样本")
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--export-feeds-dir", type=Path,
                        help="保存固定的 calib/、val/ 和 manifest.json，供 CPU/GPU 和 ONNX 复用")
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--calib-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    args = parser.parse_args(argv)
    if args.device == "cpu" and not args.ptq_only:
        parser.error("CPU 仅支持 --ptq-only；浮点训练和 QAT 请使用 CUDA")
    if args.ptq_only and args.fp_checkpoint is None:
        parser.error("--ptq-only 需要 --fp-checkpoint")
    if args.validation_dir is not None and args.calib_dir is None:
        parser.error("--validation-dir 需要 --calib-dir")
    for name in ("samples_per_class", "calib_limit", "validation_limit"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    return args


def prepare_ptq_feeds(data_dir: Path, output_dir: Path, samples_per_class: int):
    """固定采样并保存未增强的波形，供 PTQ 时用检查点中的 MFCC 前处理生成特征。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"labels": list(LABELS), "seed": SEED, "batch_size": 1, "augmentation": False}
    for split, folder in (("train", "calib"), ("val", "val")):
        dataset = SpeechCommandsKWS(str(data_dir), split=split)
        dataset.train_mode = False
        rng = random.Random(SEED)
        selected = []
        for label in LABELS:
            indices = [index for index, (_, name) in enumerate(dataset.items) if name == label]
            if len(indices) < samples_per_class:
                raise ValueError(f"{split}/{label} 样本少于 {samples_per_class}")
            selected.extend(rng.sample(indices, samples_per_class))
        rng.shuffle(selected)
        directory = output_dir / folder
        directory.mkdir()
        files, labels, sources = [], [], []
        for number, index in enumerate(selected):
            waveform, label = dataset[index]
            filename = f"{number:05d}.npz"
            np.savez(directory / filename, input=waveform.unsqueeze(0).numpy())
            files.append(filename)
            labels.append(int(label))
            sources.append(str(dataset.items[index][0]))
        manifest.update({f"{folder}_files": files, f"{folder}_labels": labels,
                         f"{folder}_sources": sources})
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output_dir / "calib", output_dir / "val"


def _create_kws_sim(model, dummy_input, args):
    """校准和重载时使用相同的量化配置，最后绑定 KWS 注意力分支的共享网格。"""
    sim = QuantizationSimModel(
        model, dummy_input, base_config_file=args.base_config,
        node_override_config_file=args.node_overrides,
    )
    configure_attention_quantizers(sim.model)
    return sim


def _run_kws_ptq(args, run):
    """以浮点检查点为起点执行 PTQ、Po2、导出和重载评估。"""
    if not args.fp_checkpoint.is_file():
        raise FileNotFoundError(args.fp_checkpoint)
    run.note_inputs(checkpoint=args.fp_checkpoint)
    if args.calib_dir is None:
        calib_dir, validation_dir = prepare_ptq_feeds(
            args.data_dir, args.export_feeds_dir or run.root / "data", args.samples_per_class)
    else:
        calib_dir = args.calib_dir
        validation_dir = args.validation_dir or calib_dir.parent / "val"
    waveform_feeds, _ = load_ptq_feeds(calib_dir, args.calib_limit)
    waveform_validation, labels = load_ptq_feeds(validation_dir, args.validation_limit)
    if not waveform_feeds or not waveform_validation:
        raise ValueError("校准和验证样本均不能为空")
    run.note_inputs(calibration=calib_dir, validation=validation_dir)
    set_seed(SEED)
    model = _new_model(args.rnn_type).eval()
    frontend = make_speech_features(DEVICE)
    # 同时恢复分类器权重和 MFCC 参数，使校准及浮点、量化评估使用相同的特征变换。
    load_checkpoint(model, args.fp_checkpoint, args.rnn_type, DEVICE, speech_features=frontend)
    feeds = extract_mfcc_feeds(waveform_feeds, frontend, DEVICE)
    validation = extract_mfcc_feeds(waveform_validation, frontend, DEVICE)

    def outputs(module):
        """拼接验证集的分类输出，发现非有限值时中止本次评估。"""
        module.eval()
        with torch.no_grad():
            result = [module(torch.from_numpy(feed["input"]).to(DEVICE)).detach().cpu().numpy()
                      for feed in validation]
        if not all(np.isfinite(value).all() for value in result):
            raise RuntimeError("KWS 输出含非有限值")
        return np.concatenate(result)

    with run.step("evaluate_fp32", "浮点模型评估"):
        stage_outputs = {"fp32": outputs(model)}
    # 将函数式算子展开为可设置量化器的模块，使用真实 MFCC 形状构建 QuantSim。
    prepared = prepare_model(model.cpu()).to(DEVICE).eval()
    dummy = torch.from_numpy(feeds[0]["input"]).to(DEVICE)
    sim = _create_kws_sim(prepared, dummy, args)
    sim.model.eval()

    # 可选回调只读评估各阶段。只需要最终网格时省略 on_stage_end。
    def evaluate_stage(name, current):
        stage_outputs[name] = outputs(current.model)

    calibration_data = (torch.from_numpy(feed["input"]).to(DEVICE) for feed in feeds)
    report = compute_encodings(sim, calibration_data, on_stage_end=evaluate_stage)
    po2_report = report["po2"]
    checkpoint = run.checkpoints / "att_mh_rnn_kws_ptq.pth"
    # 独立保存未经 QDQ 处理的主权重，恢复时再加载对应的量化编码。
    save_checkpoint(sim.get_original_model(sim.model, qdq_weights=False), checkpoint, args.rnn_type,
                    speech_features=frontend)
    sim.model.cpu().eval()
    # 导出接受单条 MFCC 的静态 ONNX，并写出供编译器使用的量化编码 JSON。
    artifacts = export_onnx_json(
        sim, output_dir=run.exports, filename_prefix="att_mh_rnn_kws_ptq",
        dummy_input_shape=(1, *FEATURE_SHAPE))
    onnx_path, enc_path = artifacts["onnx"], artifacts["encodings"]
    # 复用模型准备和量化配置，使恢复端按相同的模块名建立量化点。
    fresh = prepare_model(_new_model(args.rnn_type).eval())
    load_checkpoint(fresh, checkpoint, args.rnn_type, DEVICE, speech_features=frontend)
    restored = _create_kws_sim(fresh, dummy, args)
    # 加载所有对应的编码并锁定，直接评估导出时确定的量化网格。
    load_quantizer_encodings(restored.model, load_path=str(enc_path), skip_if_not_found=False,
                             allow_overwrite=False, verbose=False)
    with run.step("evaluate_reloaded", "重载模型评估"):
        stage_outputs["restored"] = outputs(restored.model)
        expected = stage_outputs["po2" if po2_report is not None else "ptq"]
        comparison = verify_reloaded_outputs([[expected]], [[stage_outputs["restored"]]], labels=labels)
    metadata = {
        "restored_quantized_vs_pre_export": comparison,
        "quantization_rules": sim.model._rx_quantization_rules.recurrent.snapshot(),
        "quantization_report": sim.model._rx_quantization_report,
        "config_warnings": sim.model._rx_quantization_rules.diagnostics.messages,
        "mode": "ptq-only", "device": str(DEVICE), "rnn_type": args.rnn_type,
        "fp_checkpoint": str(args.fp_checkpoint.resolve()),
        "fp_checkpoint_sha256": hashlib.sha256(args.fp_checkpoint.read_bytes()).hexdigest(),
        "calibration_dir": str(calib_dir.resolve()), "calibration_count": len(feeds),
        "validation_dir": str(validation_dir.resolve()), "validation_count": len(validation),
        "calibration_sha256": hashlib.sha256(b"".join(feed["input"].tobytes() for feed in waveform_feeds)).hexdigest(),
        "validation_sha256": hashlib.sha256(b"".join(feed["input"].tobytes() for feed in waveform_validation)).hexdigest(),
        "onnx": str(onnx_path), "encodings": str(enc_path),
    }
    if po2_report is not None:
        metadata["all_power_of_2"] = po2_report["all_power_of_2"]
    if labels is not None:
        metadata["accuracy"] = {name: classification_accuracy([[array]], labels)
                                for name, array in stage_outputs.items()}
        for name, report in metadata["accuracy"].items():
            print(f"{name} 分类精度: {report['top1_accuracy'] * 100:.2f}%")
    (run.exports / "att_mh_rnn_kws_ptq.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"验证集样本数 {len(validation)}")


# ============================================================================
# 主流程：标准 RX-MET 量化 + 加载评估
# ============================================================================
def main(argv=None):
    """启动 KWS 示例，按循环层类型组织配置、日志和导出产物。"""
    args = parse_args(argv)
    with execution(args.output_dir / args.rnn_type, f'kws_{args.rnn_type}') as run:
        run.note_inputs(dataset=args.data_dir)
        _run_kws(args, run)


def _run_kws(args, run):
    """按运行模式选择 PTQ-only 流程或含浮点训练和 QAT 的完整流程。"""
    global DEVICE
    # 训练前检查配置文件和 JSON 语法，具体量化规则由 QuantSim 结合模型校验。
    read_document(args.base_config, "--base-config (JSON1)")
    if args.node_overrides is not None:
        read_document(args.node_overrides, "--node-override-config (JSON2)")
    DEVICE = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("此示例需要 CUDA GPU，请在 rx-met GPU 镜像中使用 --gpus 启动容器")
    if args.ptq_only:
        return _run_kws_ptq(args, run)
    output_dir = run.exports
    fp_checkpoint = args.fp_checkpoint or run.checkpoints / "model_fp_kws.pth"
    set_seed(SEED)
    operator_name = "QuantGRU" if args.rnn_type == "gru" else "QuantLSTM"
    print(f"RX-MET 量化演示 — att_mh_rnn + 双向 {operator_name} + Speech Commands 12 类")
    print(f"使用设备: {DEVICE}")
    print(f"数据目录: {args.data_dir}")
    print("默认浮点训练和 QAT 各 1 epoch，用于学习完整流程；精度需充分训练后评估。")
    print(f"特征: 外置完整 MFCC，分类网络输入 {FEATURE_SHAPE}")

    with run.step("prepare_data", "加载语音数据和模型"):
        frontend = make_speech_features(DEVICE)
        # 训练、校准和测试共享外置 MFCC，分类器的量化和导出都以特征为输入。
        loaders = {name: FeatureLoader(loader, frontend)
                   for name, loader in build_dataloaders(str(args.data_dir)).items()}
        model = _new_model(args.rnn_type)
        n_params = sum(p.numel() for p in model.parameters())
        n_feat_buf = sum(b.numel() for b in frontend.buffers())
        n_rnn = sum(1 for m in model.modules() if isinstance(m, (QuantGRU, QuantLSTM)))
        print(
            f"att_mh_rnn 参数量: {n_params / 1e3:.1f}K  {operator_name} 层: {n_rnn}（均为 bidirectional）"
        )
        print(f"外置 SpeechFeatures 常量 buffer: {n_feat_buf / 1e3:.1f}K（不进入量化或 ONNX）")

    with run.step("train_fp", "训练和评估浮点模型"):
        fp_accuracy = train_floating_point(
            model, loaders["train"], loaders["test"], DEVICE, fp_checkpoint, args.rnn_type,
            speech_features=frontend,
        )

    # 先准备 FX 模型，函数式算子才有可供 QuantSim 和节点规则定位的模块。
    prepared_model = prepare_model(model)
    sample_input, _ = next(iter(loaders["train"]))
    dummy_input = sample_input.to(DEVICE)

    # dummy_input 提供样例输入，JSON1 决定基础量化点和精度。
    sim = _create_kws_sim(prepared_model, dummy_input, args)

    # 可选评估使用独立验证集，校准数据只遍历一次。
    accuracy = {}

    def evaluate_stage(name, current):
        accuracy[name] = evaluate(current.model, loaders["test"], DEVICE)

    sim.model.to(DEVICE).eval()
    # 去掉标签并放到模型所在设备。JSON1 控制校准、Po2 和普通层 bias 对齐。
    calibration_data = (x.to(DEVICE) for x, _ in islice(loaders["calib"], MAX_CALIB_BATCHES))
    compute_encodings(sim, calibration_data, on_stage_end=evaluate_stage)
    ptq_accuracy = accuracy["ptq"]
    po2_accuracy = accuracy.get("po2")

    with run.step("qat", "QAT 微调和评估"):
        # 固定量化器和 BN 的仿射参数，让其余可训练参数适应已经选定的量化网格。
        freeze_quantizer_parameters(sim.model, verbose=False, freeze_bn_affine=True)
        qat_finetune(sim, loaders["train"], DEVICE)
        # 固定导出前后的测试特征和批次顺序，避免重复提取 MFCC 时引入差异。
        test_batches = [(x.cpu(), y.cpu()) for x, y in loaders["test"]]
        qat_outputs = []
        qat_accuracy = evaluate(sim.model, test_batches, DEVICE, outputs=qat_outputs)

    qat_state_pth = run.checkpoints / "att_mh_rnn_kws_qat.pth"
    # 检查点保存未经 QDQ 的主权重，量化编码由导出的 JSON 单独保存。
    original_model = sim.get_original_model(sim.model, qdq_weights=False)
    save_checkpoint(original_model, qat_state_pth, args.rnn_type, speech_features=frontend)
    sim.model.cpu().eval()
    # 将分类器及其量化编码导出为编译器配套使用的 ONNX 和 JSON。
    artifacts = export_onnx_json(
        sim, output_dir=output_dir, filename_prefix="att_mh_rnn_kws",
        dummy_input_shape=(1, *FEATURE_SHAPE),
    )
    sim.model.to(DEVICE)
    print(f"训练态权重: {qat_state_pth}")

    # 按保存时的结构和配置重建 QuantSim，先加载主权重再恢复量化编码。
    fresh_model = _new_model(args.rnn_type).eval()
    fresh_prepared = prepare_model(fresh_model)
    load_checkpoint(fresh_prepared, qat_state_pth, args.rnn_type, DEVICE, speech_features=frontend)
    fresh_sim = _create_kws_sim(fresh_prepared, dummy_input, args)
    load_quantizer_encodings(
        fresh_sim.model, load_path=str(artifacts["encodings"]),
        skip_if_not_found=False, allow_overwrite=False, verbose=False,
    )
    with run.step("evaluate_reloaded", "重载模型评估"):
        restored_outputs = []
        reload_accuracy = evaluate(fresh_sim.model, test_batches, DEVICE, outputs=restored_outputs)
        labels = torch.cat([y for _, y in test_batches]).numpy()
        verify_reloaded_outputs(qat_outputs, restored_outputs, labels=labels)

    print_accuracy_summary(fp_accuracy, ptq_accuracy, po2_accuracy, qat_accuracy, reload_accuracy)


if __name__ == "__main__":
    main()
