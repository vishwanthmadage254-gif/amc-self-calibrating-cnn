"""
Experiment E: BatchNorm Folding, INT8 Quantization & Export for MATLAB + PYNQ FPGA
----------------------------------------------------------------------------------
Loads trained Exp D (models/ExpD.pt), folds BatchNorm into Conv1d, quantizes all
Conv & FC weights to symmetric per-channel INT8 [-127, 127], evaluates FP32 vs INT8
with full confusion matrix, and exports:
  1. exports/amc_model_fp32.onnx           -> Standard ONNX for FINN / Vitis AI / MATLAB
  2. exports/amc_model_int8.mat            -> Native MATLAB weight bundle (zero ONNX toolbox needed!)
  3. exports/amc_model_int8.json           -> PYNQ FPGA Python weight bundle
  4. exports/golden_test_vectors.mat/.json -> Stratified verification frames + FP32 & INT8 preds
"""

import json
import numpy as np
import scipy.io as sio
import torch
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from signal_gen import iq_to_tensor_np
from model import AMCCNN


def fold_bn_into_conv(conv_layer, bn_layer):
    """Fuse Conv1d + BatchNorm1d into a single equivalent Conv1d (W_fused, b_fused)."""
    w = conv_layer.weight.detach().cpu().numpy().astype(np.float64)  # [Cout, Cin, K]
    b = conv_layer.bias.detach().cpu().numpy().astype(np.float64)    # [Cout]
    gamma = bn_layer.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn_layer.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn_layer.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn_layer.running_var.detach().cpu().numpy().astype(np.float64)
    eps = bn_layer.eps

    scale = gamma / np.sqrt(var + eps)
    w_fused = w * scale[:, None, None]
    b_fused = (b - mean) * scale + beta
    return w_fused, b_fused


def quantize_per_channel_int8(w: np.ndarray):
    """Symmetric per-output-channel INT8 quantization (axis 0 = Cout)."""
    c_out = w.shape[0]
    w_int8 = np.zeros_like(w, dtype=np.int8)
    scales = np.zeros(c_out, dtype=np.float32)
    w_deq = np.zeros_like(w, dtype=np.float32)

    for oc in range(c_out):
        sl = w[oc]
        max_abs = float(np.max(np.abs(sl))) + 1e-12
        s = max_abs / 127.0
        q = np.clip(np.round(sl / s), -127, 127).astype(np.int8)
        w_int8[oc] = q
        scales[oc] = np.float32(s)
        w_deq[oc] = (q.astype(np.float64) * s).astype(np.float32)

    return w_int8, scales, w_deq


def run_fused_int8_inference(X: np.ndarray, fused_layers: list) -> np.ndarray:
    """Bit-accurate NumPy inference matching MATLAB and PYNQ INT8 execution."""
    from numpy.lib.stride_tricks import sliding_window_view

    # X: [N, 2, 1024]
    h = X.astype(np.float32)
    for layer in fused_layers:
        if layer["type"] == "conv2d_fused":
            # w_deq_py: [Cout, Cin, K]
            w = layer["w_deq_py"]
            b = layer["bias_f32"]
            K = w.shape[2]
            pad_l = (K - 1) // 2
            pad_r = K - 1 - pad_l
            h_pad = np.pad(h, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
            # windows: [N, Cin, W, K]
            wins = sliding_window_view(h_pad, window_shape=K, axis=2)
            # tensordot -> [N, W, Cout] -> transpose [N, Cout, W]
            h = np.tensordot(wins, w, axes=([1, 3], [1, 2])).transpose(0, 2, 1) + b[None, :, None]
            h = np.maximum(h, 0.0)
            # MaxPool1d stride 2
            N, C, W = h.shape
            h = h[:, :, : (W // 2) * 2].reshape(N, C, W // 2, 2).max(axis=3)
        elif layer["type"] == "fc":
            h = np.mean(h, axis=2)  # GlobalAvgPool -> [N, C]
            w = layer["w_deq_py"]   # [Cout, Cin]
            b = layer["bias_f32"]
            logits = h @ w.T + b[None, :]
            return logits
    raise RuntimeError("No FC layer found")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = np.load(cfg.DATA_DIR / "amc_datasets.npz")
    ckpt = torch.load(cfg.MODELS_DIR / "ExpD.pt", map_location="cpu", weights_only=False)

    model = AMCCNN(cfg.NUM_CLASSES)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print("=" * 64)
    print(" Experiment E: BN Folding, INT8 Quantization & MATLAB/PYNQ Export")
    print("=" * 64)

    # 1. Fold BN + Quantize Conv1..Conv4 & FC
    conv_bn_pairs = [
        ("conv1", model.conv1.conv, model.bn1),
        ("conv2", model.conv2.conv, model.bn2),
        ("conv3", model.conv3.conv, model.bn3),
        ("conv4", model.conv4.conv, model.bn4),
    ]

    fused_layers = []
    json_layers = []
    mat_dict = {
        "modClasses": np.array(cfg.MOD_CLASSES, dtype=object),
        "spf": np.int32(cfg.SPF),
        "fs": np.float64(cfg.FS),
    }

    total_weight_params = 0
    for name, conv_l, bn_l in conv_bn_pairs:
        w_f, b_f = fold_bn_into_conv(conv_l, bn_l)
        w_int8, w_scale, w_deq = quantize_per_channel_int8(w_f)
        total_weight_params += w_int8.size + b_f.size

        # Convert PyTorch [Cout, Cin, K] -> MATLAB/PYNQ [1, K, Cin, Cout]
        w_int8_ml = np.transpose(w_int8, (2, 1, 0))[None, :, :, :]
        w_deq_ml = np.transpose(w_deq, (2, 1, 0))[None, :, :, :]

        fused_layers.append({
            "type": "conv2d_fused",
            "name": name,
            "w_deq_py": w_deq,
            "bias_f32": b_f.astype(np.float32),
        })
        json_layers.append({
            "type": "conv2d_fused",
            "name": name,
            "shape": list(w_int8_ml.shape),
            "w_int8": w_int8_ml.tolist(),
            "w_scale": w_scale.tolist(),
            "bias_f32": b_f.astype(np.float32).tolist(),
        })
        mat_dict[f"{name}_w_int8"] = w_int8_ml
        mat_dict[f"{name}_w_deq"] = w_deq_ml
        mat_dict[f"{name}_w_scale"] = w_scale
        mat_dict[f"{name}_bias"] = b_f.astype(np.float32)

    # FC layer
    fc_w = model.fc.weight.detach().cpu().numpy().astype(np.float64)  # [Cout, Cin]
    fc_b = model.fc.bias.detach().cpu().numpy().astype(np.float64)
    fc_int8, fc_scale, fc_deq = quantize_per_channel_int8(fc_w)
    total_weight_params += fc_int8.size + fc_b.size

    fused_layers.append({
        "type": "fc",
        "name": "fc_out",
        "w_deq_py": fc_deq,
        "bias_f32": fc_b.astype(np.float32),
    })
    json_layers.append({
        "type": "fc",
        "name": "fc_out",
        "shape": list(fc_int8.shape),
        "w_int8": fc_int8.tolist(),
        "w_scale": fc_scale.tolist(),
        "bias_f32": fc_b.astype(np.float32).tolist(),
    })
    mat_dict["fc_out_w_int8"] = fc_int8
    mat_dict["fc_out_w_deq"] = fc_deq
    mat_dict["fc_out_w_scale"] = fc_scale
    mat_dict["fc_out_bias"] = fc_b.astype(np.float32)

    # 2. Evaluate FP32 vs INT8 across all 4 test suites
    test_suites = ["clean", "gain", "dc", "combined"]
    model_dev = model.to(device)
    fp32_res = {}
    int8_res = {}
    y_true = ds["test_y"]
    snrs = ds["test_snr"]
    snr_vals = np.unique(snrs)

    print("\n--- FP32 vs INT8 Accuracy Comparison (Python Exp D vs Exp E) ---")
    for ts in test_suites:
        X = iq_to_tensor_np(ds[f"test_{ts}_iq"], apply_calibration=True)
        with torch.no_grad():
            preds_fp32 = model_dev(torch.from_numpy(X).to(device)).argmax(dim=1).cpu().numpy()
        preds_int8 = run_fused_int8_inference(X, fused_layers).argmax(axis=1)

        acc_fp32 = float(np.mean(preds_fp32 == y_true) * 100.0)
        acc_int8 = float(np.mean(preds_int8 == y_true) * 100.0)
        fp32_res[ts] = {
            "acc": acc_fp32,
            "preds": preds_fp32,
            "acc_by_snr": np.array([np.mean(preds_fp32[snrs == s] == y_true[snrs == s]) * 100.0 for s in snr_vals]),
            "cm": confusion_matrix(y_true, preds_fp32, labels=list(range(cfg.NUM_CLASSES))),
        }
        int8_res[ts] = {
            "acc": acc_int8,
            "preds": preds_int8,
            "acc_by_snr": np.array([np.mean(preds_int8[snrs == s] == y_true[snrs == s]) * 100.0 for s in snr_vals]),
            "cm": confusion_matrix(y_true, preds_int8, labels=list(range(cfg.NUM_CLASSES))),
        }
        print(f"  test_{ts:<8s} | FP32: {acc_fp32:6.2f}% | INT8: {acc_int8:6.2f}% | Diff: {acc_int8 - acc_fp32:+5.2f}%")

    fp32_kb = ckpt["num_params"] * 4 / 1024.0
    int8_kb = total_weight_params / 1024.0
    print(f"\nModel Weight Memory: FP32 = {fp32_kb:.2f} KB -> INT8 = {int8_kb:.2f} KB ({fp32_kb / int8_kb:.2f}x compression)")

    # 3. Plots: FP32 vs INT8 Accuracy-vs-SNR + INT8 Confusion Matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    ax1.plot(snr_vals, fp32_res["clean"]["acc_by_snr"], "b-o", lw=1.8, label="Exp D (FP32)")
    ax1.plot(snr_vals, int8_res["clean"]["acc_by_snr"], "r--s", lw=1.8, label="Exp E (INT8)")
    ax1.set_title("Clean AWGN: FP32 vs INT8"); ax1.set_xlabel("SNR (dB)"); ax1.set_ylabel("Accuracy (%)"); ax1.set_ylim(0, 105); ax1.grid(True, alpha=0.3); ax1.legend()

    ax2.plot(snr_vals, fp32_res["combined"]["acc_by_snr"], "b-o", lw=1.8, label="Exp D (FP32)")
    ax2.plot(snr_vals, int8_res["combined"]["acc_by_snr"], "r--s", lw=1.8, label="Exp E (INT8)")
    ax2.set_title("Combined Impairments: FP32 vs INT8"); ax2.set_xlabel("SNR (dB)"); ax2.set_ylabel("Accuracy (%)"); ax2.set_ylim(0, 105); ax2.grid(True, alpha=0.3); ax2.legend()
    fig.suptitle(f"Python INT8 Quantization Trade-off (FP32 {fp32_kb:.1f} KB -> INT8 {int8_kb:.1f} KB)")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "py_fig6_fp32_vs_int8.png", dpi=180)
    plt.close(fig)

    # INT8 Confusion Matrix (Combined Impairments)
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = int8_res["combined"]["cm"]
    cm_pct = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    ax.imshow(cm_pct, cmap="Greens", vmin=0, vmax=100)
    ticks = np.arange(cfg.NUM_CLASSES)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(cfg.MOD_CLASSES); ax.set_yticklabels(cfg.MOD_CLASSES)
    ax.set_xlabel("Predicted Class"); ax.set_ylabel("True Class")
    ax.set_title(f"Exp E (INT8 Quantized) - Combined Impairments: {int8_res['combined']['acc']:.2f}%")
    for i in range(cfg.NUM_CLASSES):
        for j in range(cfg.NUM_CLASSES):
            c = "white" if cm_pct[i, j] > 55 else "black"
            ax.text(j, i, f"{cm_pct[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center", color=c, fontsize=9)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "py_fig7_int8_confusion_matrix.png", dpi=180)
    plt.close(fig)

    # 4. Export ONNX (for FINN / Vitis AI / MATLAB ONNX)
    onnx_path = cfg.EXPORTS_DIR / "amc_model_fp32.onnx"
    dummy = torch.randn(1, 2, cfg.SPF)
    model_cpu = model.cpu().eval()
    try:
        torch.onnx.export(
            model_cpu,
            dummy,
            str(onnx_path),
            input_names=["iq_input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
        )
        print(f"Exported ONNX model: {onnx_path}")
    except Exception as e:
        print(f"[WARN] ONNX export skipped: {e}")

    # 5. Export MATLAB .mat & PYNQ .json
    mat_path = cfg.EXPORTS_DIR / "amc_model_int8.mat"
    sio.savemat(str(mat_path), mat_dict)
    print(f"Exported MATLAB INT8 model: {mat_path}")

    json_path = cfg.EXPORTS_DIR / "amc_model_int8.json"
    with open(json_path, "w") as f:
        json.dump({
            "modClasses": cfg.MOD_CLASSES,
            "spf": cfg.SPF,
            "fs": cfg.FS,
            "layers": json_layers,
        }, f)
    print(f"Exported PYNQ INT8 JSON: {json_path}")

    # 6. Export 80 Stratified Golden Verification Vectors (across ALL SNRs!)
    rng = np.random.default_rng(cfg.SEED)
    golden_idx = []
    for c_idx in range(cfg.NUM_CLASSES):
        cls_idx = np.where(y_true == c_idx)[0]
        # Pick 20 evenly spaced across SNRs (from -6 dB to +18 dB)
        pick = cls_idx[np.linspace(0, len(cls_idx) - 1, 20, dtype=int)]
        golden_idx.extend(pick.tolist())
    golden_idx = np.array(golden_idx, dtype=int)

    iq_g = ds["test_combined_iq"][golden_idx]
    golden = {
        "raw_I": iq_g.real.astype(np.float32),
        "raw_Q": iq_g.imag.astype(np.float32),
        "true_label": [cfg.MOD_CLASSES[i] for i in y_true[golden_idx]],
        "snr_dB": snrs[golden_idx].astype(np.float32),
        "fp32_pred": [cfg.MOD_CLASSES[i] for i in fp32_res["combined"]["preds"][golden_idx]],
        "int8_pred": [cfg.MOD_CLASSES[i] for i in int8_res["combined"]["preds"][golden_idx]],
        "modClasses": cfg.MOD_CLASSES,
    }

    sio.savemat(str(cfg.EXPORTS_DIR / "golden_test_vectors.mat"), {
        "raw_I": golden["raw_I"],
        "raw_Q": golden["raw_Q"],
        "true_label": np.array(golden["true_label"], dtype=object),
        "snr_dB": golden["snr_dB"],
        "fp32_pred": np.array(golden["fp32_pred"], dtype=object),
        "int8_pred": np.array(golden["int8_pred"], dtype=object),
        "modClasses": np.array(cfg.MOD_CLASSES, dtype=object),
    })
    with open(cfg.EXPORTS_DIR / "golden_test_vectors.json", "w") as f:
        json.dump({
            "raw_I": golden["raw_I"].tolist(),
            "raw_Q": golden["raw_Q"].tolist(),
            "true_label": golden["true_label"],
            "snr_dB": golden["snr_dB"].tolist(),
            "fp32_pred": golden["fp32_pred"],
            "int8_pred": golden["int8_pred"],
            "modClasses": golden["modClasses"],
        }, f)
    print(f"Exported 80 stratified golden vectors to: {cfg.EXPORTS_DIR}")


if __name__ == "__main__":
    main()
