"""
Complete Python (PyTorch) Training & Evaluation Pipeline for Self-Calibrating AMC CNN
------------------------------------------------------------------------------------
Trains and evaluates Experiments A, B, C, and D on GPU (RTX 3050) or CPU:
  Exp A: Baseline (Raw I/Q)     + Clean AWGN Training
  Exp B: Self-Calibration       + Clean AWGN Training
  Exp C: Baseline (Raw I/Q)     + Impairment-Aware Training
  Exp D: Self-Calibration       + Impairment-Aware Training

Generates:
  - data/amc_datasets.npz
  - models/ExpA.pt .. ExpD.pt
  - results/experiment_summary.csv
  - results/figures/py_fig1..py_fig5 (constellations, Acc-vs-SNR, bar chart,
    detailed confusion matrices, and training curves)
"""

import csv
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from signal_gen import generate_modulated_frame, apply_channel_impairments, self_calibrate_iq, iq_to_tensor_np
from model import AMCCNN, count_parameters


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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

    print("=" * 64)
    print(f" Generating AMC I/Q Dataset | Classes: {cfg.MOD_CLASSES}")
    print(f" Split: Train={tot_tr}, Val={tot_va}, Test={tot_te} (SNRs {cfg.SNR_RANGE[0]}..{cfg.SNR_RANGE[-1]} dB)")
    print("=" * 64)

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
    for mode in ("clean", "gain", "dc", "combined"):
        ds[f"test_{mode}_iq"] = np.zeros((tot_te, cfg.SPF), dtype=np.complex64)

    i_tr = i_va = i_te = 0
    for c_idx, mod in enumerate(cfg.MOD_CLASSES):
        t0 = time.perf_counter()
        for snr in cfg.SNR_RANGE:
            for _ in range(n_tr):
                tx = generate_modulated_frame(mod, rng)
                ds["train_clean_iq"][i_tr] = apply_channel_impairments(tx, snr, "clean", rng)
                ds["train_imp_iq"][i_tr] = apply_channel_impairments(tx, snr, "combined", rng)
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
                for mode in ("clean", "gain", "dc", "combined"):
                    ds[f"test_{mode}_iq"][i_te] = apply_channel_impairments(tx, snr, mode, rng)
                ds["test_y"][i_te] = c_idx
                ds["test_snr"][i_te] = snr
                i_te += 1
        print(f"  {mod:<6s} done ({time.perf_counter() - t0:.1f} s)")

    out_path = cfg.DATA_DIR / "amc_datasets.npz"
    np.savez_compressed(out_path, **ds)
    print(f"Saved dataset: {out_path}")
    return ds


def plot_constellations(ds):
    high_snr = max(cfg.SNR_RANGE)
    fig, axes = plt.subplots(2, cfg.NUM_CLASSES, figsize=(12, 5.5))
    for c_idx, mod in enumerate(cfg.MOD_CLASSES):
        idx = np.where((ds["test_y"] == c_idx) & (ds["test_snr"] == high_snr))[0][0]
        raw = ds["test_combined_iq"][idx]
        cal = self_calibrate_iq(raw[None, :])[0]

        ax0 = axes[0, c_idx]
        ax0.scatter(raw.real[::cfg.SPS], raw.imag[::cfg.SPS], s=14, alpha=0.75)
        ax0.set_title(f"{mod} Raw Impaired ({high_snr} dB)")
        ax0.set_aspect("equal", "box")
        ax0.grid(True, alpha=0.3)

        ax1 = axes[1, c_idx]
        ax1.scatter(cal.real[::cfg.SPS], cal.imag[::cfg.SPS], s=14, alpha=0.75, color="#1a9850")
        ax1.set_title(f"{mod} Self-Calibrated")
        ax1.set_aspect("equal", "box")
        ax1.grid(True, alpha=0.3)

    fig.suptitle("Python Simulation: Effect of Receiver Self-Calibration (DC Removal + RMS Norm)", fontsize=12)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "py_fig1_constellation_calibration.png", dpi=180)
    plt.close(fig)


def train_one_model(X_tr, y_tr, X_va, y_va, device):
    set_seed(cfg.SEED)
    model = AMCCNN(cfg.NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    history = {"train_loss": [], "val_acc": []}
    best_acc = 0.0
    best_state = None

    t0 = time.perf_counter()
    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(yb)
        scheduler.step()

        avg_loss = running_loss / len(y_tr)
        model.eval()
        with torch.no_grad():
            preds = model(X_va_t).argmax(dim=1)
            val_acc = (preds == y_va_t).float().mean().item() * 100.0

        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)

        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 5, 10, 15, 20, cfg.MAX_EPOCHS):
            print(f"    Epoch {epoch:2d}/{cfg.MAX_EPOCHS} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:6.2f}%")

    model.load_state_dict(best_state)
    return model, history, time.perf_counter() - t0, best_acc


@torch.no_grad()
def evaluate_model(model, iq_frames, labels, snrs, apply_calibration, device):
    model.eval()
    X = iq_to_tensor_np(iq_frames, apply_calibration)
    X_t = torch.from_numpy(X).to(device)

    # Warm-up
    _ = model(X_t[:16])
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    logits_list = []
    for i in range(0, len(X_t), cfg.BATCH_SIZE):
        logits_list.append(model(X_t[i : i + cfg.BATCH_SIZE]))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    preds = torch.cat(logits_list, dim=0).argmax(dim=1).cpu().numpy()
    overall_acc = float(np.mean(preds == labels) * 100.0)

    snr_vals = np.unique(snrs)
    acc_by_snr = np.array([np.mean(preds[snrs == s] == labels[snrs == s]) * 100.0 for s in snr_vals])
    cm = confusion_matrix(labels, preds, labels=list(range(cfg.NUM_CLASSES)))
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, labels=list(range(cfg.NUM_CLASSES)), zero_division=0)

    return {
        "overall_acc": overall_acc,
        "snr_vals": snr_vals,
        "acc_by_snr": acc_by_snr,
        "cm": cm,
        "precision": prec * 100.0,
        "recall": rec * 100.0,
        "f1": f1 * 100.0,
        "preds": preds,
        "latency_ms": (elapsed / len(labels)) * 1000.0,
    }


def draw_confusion_matrix(ax, cm, title):
    cm_pct = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ticks = np.arange(cfg.NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(cfg.MOD_CLASSES)
    ax.set_yticklabels(cfg.MOD_CLASSES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")

    for i in range(cfg.NUM_CLASSES):
        for j in range(cfg.NUM_CLASSES):
            color = "white" if cm_pct[i, j] > 55 else "black"
            ax.text(j, i, f"{cm_pct[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center", color=color, fontsize=8.5)
    return im


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    ds = generate_datasets()
    plot_constellations(ds)

    experiments = [
        ("ExpA", "A: Baseline + Clean Train", "train_clean_iq", "val_clean_iq", False),
        ("ExpB", "B: Self-Cal + Clean Train", "train_clean_iq", "val_clean_iq", True),
        ("ExpC", "C: Baseline + Impairment Train", "train_imp_iq", "val_imp_iq", False),
        ("ExpD", "D: Self-Cal + Impairment Train", "train_imp_iq", "val_imp_iq", True),
    ]
    test_suites = ["clean", "gain", "dc", "combined"]
    test_titles = ["Clean AWGN", "Gain Shift", "DC Offset", "Combined Impairments"]

    results = {}
    histories = {}
    summary_rows = []

    for exp_id, exp_name, tr_key, va_key, use_cal in experiments:
        print(f"\n--- Running {exp_name} ---")
        X_tr = iq_to_tensor_np(ds[tr_key], use_cal)
        X_va = iq_to_tensor_np(ds[va_key], use_cal)
        model, hist, train_sec, best_val = train_one_model(X_tr, ds["train_y"], X_va, ds["val_y"], device)
        histories[exp_id] = hist

        n_params = count_parameters(model)
        fp32_kb = n_params * 4 / 1024.0
        torch.save(
            {
                "state_dict": model.state_dict(),
                "exp_id": exp_id,
                "exp_name": exp_name,
                "use_cal": use_cal,
                "num_params": n_params,
                "mod_classes": cfg.MOD_CLASSES,
            },
            cfg.MODELS_DIR / f"{exp_id}.pt",
        )
        print(f"  Trained {exp_id} in {train_sec:.1f}s (Best Val: {best_val:.2f}%, Params: {n_params})")

        exp_res = {}
        for ts in test_suites:
            m = evaluate_model(model, ds[f"test_{ts}_iq"], ds["test_y"], ds["test_snr"], use_cal, device)
            exp_res[ts] = m
            print(f"    test_{ts:<8s}: {m['overall_acc']:6.2f}% ({m['latency_ms']:.4f} ms/frame)")
        results[exp_id] = exp_res

        summary_rows.append([
            exp_id,
            exp_name,
            round(exp_res["clean"]["overall_acc"], 2),
            round(exp_res["gain"]["overall_acc"], 2),
            round(exp_res["dc"]["overall_acc"], 2),
            round(exp_res["combined"]["overall_acc"], 2),
            round(exp_res["combined"]["latency_ms"], 4),
            n_params,
            round(fp32_kb, 2),
        ])

    # Save CSV summary
    csv_path = cfg.RESULTS_DIR / "experiment_summary.csv"
    header = ["Experiment", "Configuration", "Clean_Pct", "Gain_Pct", "DC_Pct", "Combined_Pct", "Latency_ms", "NumParams", "FP32_KB"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(summary_rows)

    print("\n================ PYTHON EXPERIMENT SUMMARY (A - D) ================")
    print(f"{'Exp':<6} {'Configuration':<32} {'Clean':>7} {'Gain':>7} {'DC':>7} {'Comb':>7} {'KB':>7}")
    for r in summary_rows:
        print(f"{r[0]:<6} {r[1]:<32} {r[2]:6.2f}% {r[3]:6.2f}% {r[4]:6.2f}% {r[5]:6.2f}% {r[8]:7.2f}")

    # Plot 2: Accuracy vs SNR
    colors = ["#d73027", "#1f78b4", "#fe9929", "#1a9850"]
    markers = ["o-", "s-", "^-", "d-"]
    exp_ids = ["ExpA", "ExpB", "ExpC", "ExpD"]
    exp_legs = ["A: Baseline + Clean", "B: Self-Cal + Clean", "C: Baseline + Imp-Aware", "D: Self-Cal + Imp-Aware"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for idx, (ts, title) in enumerate(zip(test_suites, test_titles)):
        ax = axes[idx // 2, idx % 2]
        for e_i, eid in enumerate(exp_ids):
            m = results[eid][ts]
            ax.plot(m["snr_vals"], m["acc_by_snr"], markers[e_i], color=colors[e_i], lw=1.8, ms=5, label=exp_legs[e_i])
        ax.set_title(title)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Python PyTorch AMC: Accuracy vs. SNR Under Controlled Receiver Impairments", fontsize=13)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "py_fig2_accuracy_vs_snr.png", dpi=180)
    plt.close(fig)

    # Plot 3: Robustness Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(test_titles))
    width = 0.2
    for e_i, eid in enumerate(exp_ids):
        vals = [results[eid][ts]["overall_acc"] for ts in test_suites]
        bars = ax.bar(x + (e_i - 1.5) * width, vals, width, label=exp_legs[e_i], color=colors[e_i])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(test_titles)
    ax.set_ylabel("Overall Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.set_title("Overall Accuracy Comparison Across Receiver Impairment Regimes (Python PyTorch)")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "py_fig3_robustness_bar.png", dpi=180)
    plt.close(fig)

    # Plot 4: Detailed Confusion Matrices (2x2: Clean & Combined for Exp A vs Exp D)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    draw_confusion_matrix(axes[0, 0], results["ExpA"]["clean"]["cm"], f"Exp A (Baseline) - Clean AWGN: {results['ExpA']['clean']['overall_acc']:.1f}%")
    draw_confusion_matrix(axes[0, 1], results["ExpD"]["clean"]["cm"], f"Exp D (Self-Cal + Imp) - Clean AWGN: {results['ExpD']['clean']['overall_acc']:.1f}%")
    draw_confusion_matrix(axes[1, 0], results["ExpA"]["combined"]["cm"], f"Exp A (Baseline) - Combined Impairments: {results['ExpA']['combined']['overall_acc']:.1f}%")
    draw_confusion_matrix(axes[1, 1], results["ExpD"]["combined"]["cm"], f"Exp D (Self-Cal + Imp) - Combined Impairments: {results['ExpD']['combined']['overall_acc']:.1f}%")
    fig.suptitle("Confusion Matrices: Baseline (Exp A) vs. Proposed Self-Calibrating CNN (Exp D)", fontsize=13)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "py_fig4_confusion_matrices_all.png", dpi=180)
    plt.close(fig)

    # Plot 5: Training Loss & Validation Accuracy Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    epochs = np.arange(1, cfg.MAX_EPOCHS + 1)
    for e_i, eid in enumerate(exp_ids):
        ax1.plot(epochs, histories[eid]["train_loss"], color=colors[e_i], lw=1.8, label=exp_legs[e_i])
        ax2.plot(epochs, histories[eid]["val_acc"], color=colors[e_i], lw=1.8, label=exp_legs[e_i])
    ax1.set_title("Training Loss"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy Loss"); ax1.grid(True, alpha=0.3); ax1.legend(fontsize=8.5)
    ax2.set_title("Validation Accuracy"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)"); ax2.grid(True, alpha=0.3); ax2.legend(fontsize=8.5)
    fig.suptitle("PyTorch Training Convergence (Experiments A–D)")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "py_fig5_training_curves.png", dpi=180)
    plt.close(fig)

    print(f"\nSaved all Python figures to: {cfg.FIGURES_DIR}")


if __name__ == "__main__":
    main()
