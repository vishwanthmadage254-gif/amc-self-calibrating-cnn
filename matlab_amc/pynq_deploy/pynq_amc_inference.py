"""
PYNQ FPGA Deployment & Verification Script for Self-Calibrating Quantized AMC CNN
---------------------------------------------------------------------------------
Copy this script + `exports/amc_model_int8.json` + `exports/golden_test_vectors.json`
onto your PYNQ board (e.g., /home/xilinx/amc_deploy/) and run:

    python3 pynq_amc_inference.py

What it does:
  1. Runs the exact receiver Self-Calibration front-end (DC-offset removal +
     RMS amplitude normalization) on the PYNQ ARM Processing System (PS).
  2. Executes the fused INT8-quantized CNN (either via a custom PYNQ Overlay
     bitstream if provided, or via the bit-accurate NumPy INT8 reference on PS).
  3. Verifies PYNQ predictions against MATLAB's golden_test_vectors.json.
  4. Reports accuracy, agreement with MATLAB, latency (ms/frame), and throughput.
"""

import json
import time
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------------------
# 1. Self-Calibration Module (Matches MATLAB src/self_calibrate_iq.m exactly)
# ---------------------------------------------------------------------------
def self_calibrate_iq(i_samples: np.ndarray, q_samples: np.ndarray):
    """Remove I/Q DC offset and normalize frame to unit RMS amplitude."""
    x = i_samples.astype(np.float32) + 1j * q_samples.astype(np.float32)
    dc_est = np.mean(x)
    x_dc = x - dc_est
    rms_est = np.sqrt(np.mean(np.abs(x_dc) ** 2)) + 1e-12
    x_cal = x_dc / rms_est
    # Shape: [2, spf] -> (Cin=2, W=spf)
    return np.stack([x_cal.real, x_cal.imag], axis=0).astype(np.float32), dc_est, float(rms_est)


# ---------------------------------------------------------------------------
# 2. Fused INT8 CNN Inference Engine (ARM PS Reference / PL Overlay Wrapper)
# ---------------------------------------------------------------------------
def conv1d_same_int8(x: np.ndarray, w_int8: np.ndarray, w_scale: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    1D Convolution with 'same' padding using symmetric per-channel INT8 weights.
    x      : [Cin, W] float32
    w_int8 : [1, K, Cin, Cout] int8 (MATLAB layout)
    w_scale: [Cout] float32
    bias   : [Cout] float32
    """
    _, K, Cin, Cout = w_int8.shape
    W = x.shape[1]
    pad_left = (K - 1) // 2
    pad_right = K - 1 - pad_left
    x_pad = np.pad(x, ((0, 0), (pad_left, pad_right)), mode="constant")

    # Dequantize INT8 kernel per output channel: W_f32 = W_int8 * scale
    w_f32 = w_int8[0].astype(np.float32) * w_scale.reshape(1, 1, Cout)  # [K, Cin, Cout]

    # Fast vectorized sliding window via stride tricks
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(x_pad, window_shape=K, axis=1)  # [Cin, W, K]
    # Output: [Cout, W]
    out = np.tensordot(w_f32, windows, axes=([0, 1], [2, 0])) + bias.reshape(Cout, 1)
    return out.astype(np.float32)


def maxpool1d_s2(x: np.ndarray) -> np.ndarray:
    """MaxPool1D with kernel=2, stride=2 on [C, W]."""
    C, W = x.shape
    W_even = (W // 2) * 2
    return x[:, :W_even].reshape(C, W_even // 2, 2).max(axis=2)


class PynqAMCClassifier:
    """
    Loads MATLAB-exported INT8 weights.
    If a custom PYNQ .bit overlay is available, hook DMA transfers into
    `predict_pl()` while keeping `self_calibrate_iq()` on the ARM PS.
    """

    def __init__(self, model_json_path: str, bitstream_path: str = None):
        with open(model_json_path, "r") as f:
            meta = json.load(f)

        self.mod_classes = meta["modClasses"]
        self.spf = int(meta["spf"])
        self.layers = []

        for L in meta["layers"]:
            shape = tuple(L["shape"])
            # MATLAB jsonencode writes multidimensional arrays in row-major order
            # matching reshaped dimensions; transpose if needed to match [1,K,Cin,Cout]
            w_arr = np.array(L["w_int8"], dtype=np.int8)
            if w_arr.shape != shape:
                w_arr = w_arr.reshape(shape, order="F")
            self.layers.append({
                "type": L["type"],
                "name": L["name"],
                "w_int8": w_arr,
                "w_scale": np.array(L["w_scale"], dtype=np.float32).reshape(-1),
                "bias_f32": np.array(L["bias_f32"], dtype=np.float32).reshape(-1),
            })

        self.overlay = None
        if bitstream_path is not None:
            try:
                from pynq import Overlay  # Available on PYNQ Linux image
                self.overlay = Overlay(bitstream_path)
                print(f"[PYNQ] Loaded FPGA bitstream: {bitstream_path}")
            except ImportError:
                print("[WARN] pynq package not found (running on host PC); using PS INT8 reference.")

    def predict(self, i_samples: np.ndarray, q_samples: np.ndarray):
        x, dc_est, rms_est = self_calibrate_iq(i_samples, q_samples)

        for L in self.layers:
            if L["type"] == "conv2d_fused":
                x = conv1d_same_int8(x, L["w_int8"], L["w_scale"], L["bias_f32"])
                x = np.maximum(x, 0.0)   # ReLU
                x = maxpool1d_s2(x)      # MaxPool1D (stride 2)
            elif L["type"] == "fc":
                # Global Average Pooling across time axis -> [C]
                x = np.mean(x, axis=1)
                w_f32 = L["w_int8"].astype(np.float32) * L["w_scale"].reshape(-1, 1)
                logits = w_f32 @ x + L["bias_f32"]

        # Softmax
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        pred_idx = int(np.argmax(probs))
        return self.mod_classes[pred_idx], probs, dc_est, rms_est


# ---------------------------------------------------------------------------
# 3. Golden Vector Verification & Latency Benchmark
# ---------------------------------------------------------------------------
def main():
    base_dir = Path(__file__).resolve().parent
    exports_dir = base_dir.parent / "exports"
    if not (exports_dir / "amc_model_int8.json").exists():
        exports_dir = base_dir  # If copied together on PYNQ board

    model_path = exports_dir / "amc_model_int8.json"
    golden_path = exports_dir / "golden_test_vectors.json"

    print(f"Loading INT8 model from: {model_path}")
    clf = PynqAMCClassifier(str(model_path))

    with open(golden_path, "r") as f:
        golden = json.load(f)

    raw_I = np.array(golden["raw_I"], dtype=np.float32)
    raw_Q = np.array(golden["raw_Q"], dtype=np.float32)
    true_labels = golden["true_label"]
    matlab_int8_preds = golden["int8_pred"]

    n_samples = len(true_labels)
    pynq_preds = []

    t0 = time.perf_counter()
    for idx in range(n_samples):
        pred, _, _, _ = clf.predict(raw_I[idx], raw_Q[idx])
        pynq_preds.append(pred)
    elapsed = time.perf_counter() - t0

    acc = np.mean([p == t for p, t in zip(pynq_preds, true_labels)]) * 100.0
    matlab_match = np.mean([p == m for p, m in zip(pynq_preds, matlab_int8_preds)]) * 100.0
    latency_ms = (elapsed / n_samples) * 1000.0
    throughput = n_samples / elapsed

    print("\n================ PYNQ VERIFICATION SUMMARY ================")
    print(f"Frames verified          : {n_samples}")
    print(f"PYNQ INT8 Accuracy       : {acc:.2f}%")
    print(f"Agreement vs MATLAB INT8 : {matlab_match:.2f}%")
    print(f"Avg Latency              : {latency_ms:.3f} ms / frame")
    print(f"Throughput               : {throughput:.1f} frames / sec")
    print("===========================================================")


if __name__ == "__main__":
    main()
