"""
Upgraded v2 Pipeline: 8-Class Multi-Fading Self-Calibrating AMC CNN
-------------------------------------------------------------------
Trains, evaluates, quantizes (INT8), and exports for MATLAB R2026a & PYNQ FPGA:
  - 8 Digital Classes: BPSK, QPSK, 8PSK, 16QAM, 64QAM, PAM4, 2FSK, 4FSK
  - Multi-Channel Fading: AWGN + Rayleigh + Rician multipath + randomized RRC roll-off
  - Controlled comparison:
      Exp A (Baseline Raw I/Q + Clean AWGN Train)
      Exp D (Self-Calibration + Multi-Fading Impairment-Aware Train)
      Exp E (Fused Conv+BN Symmetric Per-Channel INT8 Quantized)
"""

import csv
import json
import time
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config_v2 as cfg
from signal_gen_v2 import generate_modulated_frame, apply_channel_impairments, self_calibrate_iq, iq_to_tensor_np
from model_v2 import AMCCNNv2, count_parameters


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_datasets():
    rng = np.random.default_rng(cfg.SEED)
    n_snr = len(cfg.SNR_RANGE)
    n_cell = cfg.FRAMES_PER_MOD_PER_SNR
    n_tr = round(n_cell * cfg.TRAIN_RATIO)
    n_va = round(n_cell * cfg.VAL_RATIO)
    n_te = n_cell - n_tr - n_va

    tot_tr = cfg.NUM_CLASSES * n_snr * n_tr
    tot_va = cfg.NUM_CLASSES * n_snr * n_va
    tot_te = cfg.NUM_CLASSES * n_snr * n_te

    print("=" * 68)
    print(f" Generating v2 8-Class Multi-Fading Dataset: {cfg.MOD_CLASSES}")
    print(f" Split: Train={tot_tr}, Val={tot_va}, Test={tot_te} x 5 suites")
    print("=" * 68)

    ds = {
        "train_clean_iq": np.zeros((tot_tr, cfg.SPF), dtype=np.complex64),
        "train_imp_iq": np.zeros((tot_tr, cfg.SPF), dtype=np.complex64),
        "train_y": np.zeros(tot_tr, dtype=np.int64),
        "train_snr": np.zeros(tot_tr, dtype=np.float32),
        "val_clean_iq": np.zeros((tot_va, cfg.SPF), dtype=np.complex64),
        "val_imp_iq": np.zeros((tot_va, cfg.SPF), dtype=np.complex64),
        "val_y": np.zeros(tot_va, dtype=np.int64),
        "val_snr": np.zeros(tot_va, dtype=np.float32),
        "test_y": np.zeros(tot_te, dtype=np.int64),
        "test_snr": np.zeros(tot_te, dtype=np.float32),
    }
    test_modes = ("clean", "fading", "gain", "dc", "combined")
    for mode in test_modes:
        ds[f"test_{mode}_iq"] = np.zeros((tot_te, cfg.SPF), dtype=np.complex64)

    i_tr = i_va = i_te = 0
    for c_idx, mod in enumerate(cfg.MOD_CLASSES):
        t0 = time.perf_counter()
        for snr in cfg.SNR_RANGE:
            for _ in range(n_tr):
                tx = generate_modulated_frame(mod, rng)
                ds["train_clean_iq"][i_tr] = apply_channel_impairments(tx, snr, "clean", rng)
                # Mix 25% clean + 25% fading + 50% full combined for broad generalization
                p = rng.random()
                tr_mode = "clean" if p < 0.25 else ("fading" if p < 0.50 else "combined")
                ds["train_imp_iq"][i_tr] = apply_channel_impairments(tx, snr, tr_mode, rng)
                ds["train_y"][i_tr] = c_idx
                ds["train_snr"][i_tr] = snr
                i_tr += 1
            for _ in range(n_va):
                tx = generate_modulated_frame(mod, rng)
                ds["val_clean_iq"][i_va] = apply_channel_impairments(tx, snr, "clean", rng)
                ds["val_imp_iq"][i_va] = apply_channel_impairments(tx, snr, "combined", rng)
                ds["val_y"][i_va] = c_idx
                ds["val_snr"][i_va] = snr
                i_va += 1
            for _ in range(n_te):
                tx = generate_modulated_frame(mod, rng)
                for mode in test_modes:
                    ds[f"test_{mode}_iq"][i_te] = apply_channel_impairments(tx, snr, mode, rng)
                ds["test_y"][i_te] = c_idx
                ds["test_snr"][i_te] = snr
                i_te += 1
        print(f"  {mod:<6s} done ({time.perf_counter() - t0:.1f} s)")

    out_path = cfg.DATA_DIR / "amc_v2_8class_datasets.npz"
    np.savez_compressed(out_path, **ds)
    print(f"Saved dataset: {out_path}")
    return ds


def train_model(X_tr, y_tr, X_va, y_va, device):
    set_seed(cfg.SEED)
    model = AMCCNNv2(cfg.NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.MAX_EPOCHS, eta_min=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    best_acc = 0.0
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(X_va_t), 256):
                preds.append(model(X_va_t[i : i + 256]).argmax(dim=1))
            val_acc = (torch.cat(preds) == y_va_t).float().mean().item() * 100.0

        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 5, 10, 15, 20, 25, cfg.MAX_EPOCHS):
            print(f"    Epoch {epoch:2d}/{cfg.MAX_EPOCHS} | Loss: {total_loss/len(y_tr):.4f} | Val Acc: {val_acc:6.2f}%")

    model.load_state_dict(best_state)
    return model, time.perf_counter() - t0, best_acc


@torch.no_grad()
def evaluate_fp32(model, iq_frames, labels, snrs, use_cal, device):
    model.eval()
    X = iq_to_tensor_np(iq_frames, use_cal)
    X_t = torch.from_numpy(X).to(device)
    preds = []
    for i in range(0, len(X_t), 256):
        preds.append(model(X_t[i : i + 256]).argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds)
    snr_vals = np.unique(snrs)
    return {
        "acc": float(np.mean(preds == labels) * 100.0),
        "high_snr_acc": float(np.mean(preds[snrs >= 10] == labels[snrs >= 10]) * 100.0),
        "snr_vals": snr_vals,
        "acc_by_snr": np.array([np.mean(preds[snrs == s] == labels[snrs == s]) * 100.0 for s in snr_vals]),
        "cm": confusion_matrix(labels, preds, labels=list(range(cfg.NUM_CLASSES))),
        "cm_high_snr": confusion_matrix(labels[snrs >= 10], preds[snrs >= 10], labels=list(range(cfg.NUM_CLASSES))),
        "preds": preds,
    }


def fold_bn_into_conv(conv_layer, bn_layer):
    w = conv_layer.weight.detach().cpu().numpy().astype(np.float64)
    b = conv_layer.bias.detach().cpu().numpy().astype(np.float64)
    gamma = bn_layer.weight.detach().cpu().numpy().astype(np.float64)
    beta = bn_layer.bias.detach().cpu().numpy().astype(np.float64)
    mean = bn_layer.running_mean.detach().cpu().numpy().astype(np.float64)
    var = bn_layer.running_var.detach().cpu().numpy().astype(np.float64)
    scale = gamma / np.sqrt(var + bn_layer.eps)
    return w * scale[:, None, None], (b - mean) * scale + beta


def quantize_per_channel_int8(w: np.ndarray):
    c_out = w.shape[0]
    w_int8 = np.zeros_like(w, dtype=np.int8)
    scales = np.zeros(c_out, dtype=np.float32)
    w_deq = np.zeros_like(w, dtype=np.float32)
    for oc in range(c_out):
        max_abs = float(np.max(np.abs(w[oc]))) + 1e-12
        s = max_abs / 127.0
        q = np.clip(np.round(w[oc] / s), -127, 127).astype(np.int8)
        w_int8[oc] = q
        scales[oc] = np.float32(s)
        w_deq[oc] = (q.astype(np.float64) * s).astype(np.float32)
    return w_int8, scales, w_deq


def run_int8_inference(X: np.ndarray, fused_layers: list) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view
    # Run in batches of 256 to keep RAM low
    out_logits = []
    for start in range(0, len(X), 256):
        h = X[start : start + 256].astype(np.float32)
        for layer in fused_layers:
            if layer["type"] == "conv2d_fused":
                w = layer["w_deq_py"]
                b = layer["bias_f32"]
                K = w.shape[2]
                pad_l = (K - 1) // 2
                pad_r = K - 1 - pad_l
                h_pad = np.pad(h, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
                wins = sliding_window_view(h_pad, window_shape=K, axis=2)
                h = np.tensordot(wins, w, axes=([1, 3], [1, 2])).transpose(0, 2, 1) + b[None, :, None]
                h = np.maximum(h, 0.0)
                N, C, W = h.shape
                h = h[:, :, : (W // 2) * 2].reshape(N, C, W // 2, 2).max(axis=3)
            elif layer["type"] == "fc":
                h = np.mean(h, axis=2)
                out_logits.append(h @ layer["w_deq_py"].T + layer["bias_f32"][None, :])
    return np.concatenate(out_logits, axis=0)


def draw_cm(ax, cm, title, cmap="Blues"):
    cm_pct = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    ax.imshow(cm_pct, cmap=cmap, vmin=0, vmax=100)
    ticks = np.arange(cfg.NUM_CLASSES)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(cfg.MOD_CLASSES, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(cfg.MOD_CLASSES, fontsize=8.5)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title, fontsize=10, fontweight="bold")
    for i in range(cfg.NUM_CLASSES):
        for j in range(cfg.NUM_CLASSES):
            c = "white" if cm_pct[i, j] > 55 else "black"
            ax.text(j, i, f"{cm_pct[i, j]:.0f}%", ha="center", va="center", color=c, fontsize=7.5)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ds = generate_datasets()
    test_modes = ("clean", "fading", "gain", "dc", "combined")
    test_titles = ["Clean AWGN", "Rayleigh/Rician Fading", "Gain Shift", "DC Offset", "Combined (Fading+Imp)"]

    # 1. Train Baseline (Exp A)
    print("\n--- Training Exp A (8-Class Baseline Raw I/Q + Clean AWGN) ---")
    X_tr_A = iq_to_tensor_np(ds["train_clean_iq"], False)
    X_va_A = iq_to_tensor_np(ds["val_clean_iq"], False)
    netA, tA, _ = train_model(X_tr_A, ds["train_y"], X_va_A, ds["val_y"], device)
    torch.save(netA.state_dict(), cfg.MODELS_DIR / "ExpA_v2.pt")
    print(f"  Exp A trained in {tA:.1f}s (Params: {count_parameters(netA)})")

    # 2. Train Proposed (Exp D: Self-Cal + Multi-Fading Impairment-Aware)
    print("\n--- Training Exp D (8-Class Self-Cal + Multi-Fading Impairment-Aware) ---")
    X_tr_D = iq_to_tensor_np(ds["train_imp_iq"], True)
    X_va_D = iq_to_tensor_np(ds["val_imp_iq"], True)
    netD, tD, _ = train_model(X_tr_D, ds["train_y"], X_va_D, ds["val_y"], device)
    torch.save(netD.state_dict(), cfg.MODELS_DIR / "ExpD_v2.pt")
    n_params = count_parameters(netD)
    print(f"  Exp D trained in {tD:.1f}s (Params: {n_params})")

    # 3. BN Folding + INT8 Quantization (Exp E)
    conv_bn_pairs = [
        ("conv1", netD.conv1.conv, netD.bn1),
        ("conv2", netD.conv2.conv, netD.bn2),
        ("conv3", netD.conv3.conv, netD.bn3),
        ("conv4", netD.conv4.conv, netD.bn4),
        ("conv5", netD.conv5.conv, netD.bn5),
    ]
    fused_layers, json_layers = [], []
    mat_dict = {
        "modClasses": np.array(cfg.MOD_CLASSES, dtype=object),
        "spf": np.int32(cfg.SPF),
        "fs": np.float64(cfg.FS),
    }
    total_w = 0
    for name, conv_l, bn_l in conv_bn_pairs:
        wf, bf = fold_bn_into_conv(conv_l, bn_l)
        wi8, ws, wdeq = quantize_per_channel_int8(wf)
        total_w += wi8.size + bf.size
        wi8_ml = np.transpose(wi8, (2, 1, 0))[None, :, :, :]
        wdeq_ml = np.transpose(wdeq, (2, 1, 0))[None, :, :, :]
        fused_layers.append({"type": "conv2d_fused", "name": name, "w_deq_py": wdeq, "bias_f32": bf.astype(np.float32)})
        json_layers.append({"type": "conv2d_fused", "name": name, "shape": list(wi8_ml.shape), "w_int8": wi8_ml.tolist(), "w_scale": ws.tolist(), "bias_f32": bf.astype(np.float32).tolist()})
        mat_dict[f"{name}_w_int8"] = wi8_ml
        mat_dict[f"{name}_w_deq"] = wdeq_ml
        mat_dict[f"{name}_w_scale"] = ws
        mat_dict[f"{name}_bias"] = bf.astype(np.float32)

    fc_w = netD.fc.weight.detach().cpu().numpy().astype(np.float64)
    fc_b = netD.fc.bias.detach().cpu().numpy().astype(np.float64)
    fc_i8, fc_s, fc_deq = quantize_per_channel_int8(fc_w)
    total_w += fc_i8.size + fc_b.size
    fused_layers.append({"type": "fc", "name": "fc_out", "w_deq_py": fc_deq, "bias_f32": fc_b.astype(np.float32)})
    json_layers.append({"type": "fc", "name": "fc_out", "shape": list(fc_i8.shape), "w_int8": fc_i8.tolist(), "w_scale": fc_s.tolist(), "bias_f32": fc_b.astype(np.float32).tolist()})
    mat_dict["fc_out_w_int8"] = fc_i8
    mat_dict["fc_out_w_deq"] = fc_deq
    mat_dict["fc_out_w_scale"] = fc_s
    mat_dict["fc_out_bias"] = fc_b.astype(np.float32)

    # 4. Evaluate Exp A, Exp D (FP32), and Exp E (INT8) on all 5 test suites
    resA, resD, resE = {}, {}, {}
    y_true, snrs = ds["test_y"], ds["test_snr"]
    snr_vals = np.unique(snrs)

    print("\n================ 8-CLASS MULTI-FADING RESULTS (ALL SNRs / SNR>=10dB) ================")
    rows = []
    for mode in test_modes:
        resA[mode] = evaluate_fp32(netA, ds[f"test_{mode}_iq"], y_true, snrs, False, device)
        resD[mode] = evaluate_fp32(netD, ds[f"test_{mode}_iq"], y_true, snrs, True, device)
        X_cal = iq_to_tensor_np(ds[f"test_{mode}_iq"], True)
        pE = run_int8_inference(X_cal, fused_layers).argmax(axis=1)
        resE[mode] = {
            "acc": float(np.mean(pE == y_true) * 100.0),
            "high_snr_acc": float(np.mean(pE[snrs >= 10] == y_true[snrs >= 10]) * 100.0),
            "acc_by_snr": np.array([np.mean(pE[snrs == s] == y_true[snrs == s]) * 100.0 for s in snr_vals]),
            "cm": confusion_matrix(y_true, pE, labels=list(range(cfg.NUM_CLASSES))),
            "cm_high_snr": confusion_matrix(y_true[snrs >= 10], pE[snrs >= 10], labels=list(range(cfg.NUM_CLASSES))),
            "preds": pE,
        }
        print(f"  {mode:<10s} | ExpA: {resA[mode]['acc']:5.2f}% ({resA[mode]['high_snr_acc']:5.1f}%) | "
              f"ExpD FP32: {resD[mode]['acc']:5.2f}% ({resD[mode]['high_snr_acc']:5.1f}%) | "
              f"ExpE INT8: {resE[mode]['acc']:5.2f}% ({resE[mode]['high_snr_acc']:5.1f}%)")
        rows.append([mode, round(resA[mode]["acc"], 2), round(resD[mode]["acc"], 2), round(resE[mode]["acc"], 2),
                     round(resD[mode]["high_snr_acc"], 2), round(resE[mode]["high_snr_acc"], 2)])

    fp32_kb = n_params * 4 / 1024.0
    int8_kb = total_w / 1024.0
    print(f"\nModel Memory: FP32 = {fp32_kb:.2f} KB -> INT8 = {int8_kb:.2f} KB ({fp32_kb / int8_kb:.2f}x compression)")

    with open(cfg.RESULTS_DIR / "v2_8class_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["TestSuite", "ExpA_AllSNR", "ExpD_FP32_AllSNR", "ExpE_INT8_AllSNR", "ExpD_HighSNR10dB", "ExpE_HighSNR10dB"])
        w.writerows(rows)

    # 5. Figures: 8x8 Confusion Matrices & Accuracy-vs-SNR
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    draw_cm(axes[0], resA["combined"]["cm"], f"Exp A Baseline (Combined): {resA['combined']['acc']:.1f}%", "Reds")
    draw_cm(axes[1], resE["combined"]["cm"], f"Exp E INT8 (Combined All SNRs): {resE['combined']['acc']:.1f}%", "Blues")
    draw_cm(axes[2], resE["combined"]["cm_high_snr"], f"Exp E INT8 (Combined SNR>=10dB): {resE['combined']['high_snr_acc']:.1f}%", "Greens")
    fig.suptitle("8-Class Multi-Fading Confusion Matrices (BPSK, QPSK, 8PSK, 16QAM, 64QAM, PAM4, 2FSK, 4FSK)", fontsize=12)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "v2_fig1_confusion_matrices_8class.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for idx, (mode, title) in enumerate(zip(test_modes, test_titles)):
        ax = axes[idx // 3, idx % 3]
        ax.plot(snr_vals, resA[mode]["acc_by_snr"], "r-o", lw=1.8, ms=4, label="Exp A (Baseline)")
        ax.plot(snr_vals, resD[mode]["acc_by_snr"], "b-s", lw=1.8, ms=4, label="Exp D (Self-Cal FP32)")
        ax.plot(snr_vals, resE[mode]["acc_by_snr"], "g--^", lw=1.8, ms=4, label="Exp E (Self-Cal INT8)")
        ax.set_title(title); ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    axes[1, 2].axis("off")
    fig.suptitle("8-Class Multi-Fading Accuracy vs. SNR (Baseline vs. Self-Calibrating FP32 & INT8)", fontsize=13)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "v2_fig2_accuracy_vs_snr_8class.png", dpi=180)
    plt.close(fig)

    # 6. Export ONNX + MATLAB .mat + PYNQ .json + 120 Stratified Golden Vectors
    onnx_path = cfg.EXPORTS_DIR / "amc_v2_8class_fp32.onnx"
    try:
        torch.onnx.export(netD.cpu().eval(), torch.randn(1, 2, cfg.SPF), str(onnx_path),
                          input_names=["iq_input"], output_names=["logits"], opset_version=17, dynamo=False)
        print(f"Exported ONNX: {onnx_path}")
    except Exception as e:
        print(f"[WARN] ONNX export skipped: {e}")

    sio.savemat(str(cfg.EXPORTS_DIR / "amc_v2_8class_int8.mat"), mat_dict)
    with open(cfg.EXPORTS_DIR / "amc_v2_8class_int8.json", "w") as f:
        json.dump({"modClasses": cfg.MOD_CLASSES, "spf": cfg.SPF, "fs": cfg.FS, "layers": json_layers}, f)

    golden_idx = []
    for c_idx in range(cfg.NUM_CLASSES):
        cls_idx = np.where(y_true == c_idx)[0]
        golden_idx.extend(cls_idx[np.linspace(0, len(cls_idx) - 1, 15, dtype=int)].tolist())
    golden_idx = np.array(golden_idx, dtype=int)
    iq_g = ds["test_combined_iq"][golden_idx]

    sio.savemat(str(cfg.EXPORTS_DIR / "golden_test_vectors_v2.mat"), {
        "raw_I": iq_g.real.astype(np.float32),
        "raw_Q": iq_g.imag.astype(np.float32),
        "true_label": np.array([cfg.MOD_CLASSES[i] for i in y_true[golden_idx]], dtype=object),
        "snr_dB": snrs[golden_idx].astype(np.float32),
        "int8_pred": np.array([cfg.MOD_CLASSES[i] for i in resE["combined"]["preds"][golden_idx]], dtype=object),
        "modClasses": np.array(cfg.MOD_CLASSES, dtype=object),
    })
    with open(cfg.EXPORTS_DIR / "golden_test_vectors_v2.json", "w") as f:
        json.dump({
            "raw_I": iq_g.real.astype(np.float32).tolist(),
            "raw_Q": iq_g.imag.astype(np.float32).tolist(),
            "true_label": [cfg.MOD_CLASSES[i] for i in y_true[golden_idx]],
            "snr_dB": snrs[golden_idx].astype(np.float32).tolist(),
            "int8_pred": [cfg.MOD_CLASSES[i] for i in resE["combined"]["preds"][golden_idx]],
            "modClasses": cfg.MOD_CLASSES,
        }, f)
    print(f"Exported MATLAB .mat, PYNQ .json & 120 golden vectors to: {cfg.EXPORTS_DIR}")


if __name__ == "__main__":
    main()
