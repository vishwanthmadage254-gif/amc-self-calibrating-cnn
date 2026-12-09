# Project Report & Experimental Results

## Project Title
**Design and FPGA Implementation of a Self-Calibrating, Quantized CNN for Robust Automatic Modulation Classification Using NI USRP-2920 SDR and PYNQ FPGA**

**Course / Institution:** Digital Communication Systems (EL) — RV College of Engineering  
**Software & Hardware Stack:** MATLAB R2026a Update 5 (Communications, Deep Learning, DSP, Signal Processing & Parallel Computing Toolboxes), NVIDIA GeForce RTX 3050 GPU, NI USRP-2920 SDR, PYNQ FPGA

---

## 1. System Architecture

```text
RF Signal (915 MHz, fs = 200 kHz)
   │
   ▼
NI USRP-2920 SDR Acquisition (100 MHz Master Clock / Decimation 500)
   │
   ▼
Complex Baseband I/Q Frame Extraction (1024 samples = 128 symbols @ 8 sps)
   │
   ▼
Receiver Self-Calibration Module (src/self_calibrate_iq.m)
   ├── Stage 1: I/Q DC-Offset Removal        (x_dc  = x - mean(x))
   ├── Stage 2: RMS Amplitude Normalization  (x_cal = x_dc / rms(x_dc))
   └── Stage 3: Optional 4th-Power CFO Comp  (toggleable extension)
   │
   ▼
Lightweight 1D/2D CNN Classifier (22,076 params, 4× Conv-BN-ReLU-Pool + GAP + FC)
   │
   ▼
BatchNorm Folding + Symmetric Per-Channel INT8 Quantization (21.56 KB)
   │
   ▼
PYNQ FPGA Deployment & Verification (100% agreement vs. MATLAB INT8)
   │
   ▼
Predicted Modulation Class: {BPSK, QPSK, 8-PSK, 16-QAM}
```

---

## 2. Dataset & Experimental Setup

- **Modulation Classes (4):** `BPSK`, `QPSK`, `8PSK`, `16QAM`
- **Waveform Formatting:** Gray-coded symbols, Root-Raised Cosine (RRC) pulse shaping (`rolloff = 0.35`, `span = 4` symbols, `sps = 8`), frame length `1024` samples (`128` symbols/frame).
- **SNR Range:** `-6 dB` to `+18 dB` in `2 dB` steps (`13` SNR levels).
- **Leakage-Free Split:** Independent transmissions per frame (`70%` Train = `4,368` frames, `15%` Val = `936` frames, `15%` Test = `936` frames).
- **Controlled Stress-Test Suites (same held-out test transmissions):**
  1. `test_clean` — AWGN + random carrier phase (`[-π, π]`)
  2. `test_gain` — AWGN + random phase + receiver gain variation (`0.25×` to `3.0×`, log-uniform)
  3. `test_dc` — AWGN + random phase + receiver I/Q DC offset (`[-0.25, +0.25]`)
  4. `test_combined` — AWGN + random phase + gain shift + I/Q DC offset + CFO (`[-150, +150] Hz`)
- **Training Setup:** Adam optimizer, `20` epochs, mini-batch size `64`, initial LR `2e-3` (×0.5 every 7 epochs), L2 regularization `1e-4`, trained on NVIDIA GeForce RTX 3050 GPU (~41 s per model).

---

## 3. Experimental Results (Experiments A–E)

| Experiment | System Configuration | Clean AWGN | Gain Shift | DC Offset | **Combined Impairments** | GPU Latency (ms/frame) | Weight Memory |
|---|---|---:|---:|---:|---:|---:|---:|
| **Exp A** | Baseline (Raw I/Q) + Clean Train | 91.13% | 48.50% | 84.30% | **47.54%** | 0.099 ms | 86.23 KB (FP32) |
| **Exp B** | Self-Calibration + Clean Train | 89.00% | 87.50% | 87.82% | **89.64%** | 0.096 ms | 86.23 KB (FP32) |
| **Exp C** | Baseline + Impairment-Aware Train | 77.78% | 72.44% | 77.67% | **78.10%** | 0.084 ms | 86.23 KB (FP32) |
| **Exp D** | **Self-Calibration + Impairment-Aware (FP32)** | **90.38%** | **88.78%** | **89.53%** | **91.03%** | 0.099 ms | 86.23 KB (FP32) |
| **Exp E** | **INT8 Quantized (Fused Conv+BN)** | **90.49%** | **88.46%** | **89.53%** | **90.71%** | — | **21.56 KB (INT8)** |

### Key Findings
1. **Severe Baseline Vulnerability (Exp A):** Under receiver gain and I/Q DC-offset variations, the conventional baseline CNN drops from **91.13% → 47.54%** (a **-43.59%** degradation).
2. **Self-Calibration Without Retraining (Exp B):** Adding only the lightweight self-calibration front-end recovers accuracy to **89.64%** (**+42.10%** gain) without ever training on impaired data.
3. **Impairment-Aware Training Alone Is Insufficient (Exp C):** Training on impaired raw I/Q without calibration reaches only **78.10%** on combined impairments and reduces clean AWGN accuracy to **77.78%**.
4. **Best Combined System (Exp D):** Combining self-calibration with impairment-aware training achieves **91.03%** under combined impairments and **90.38%** on clean AWGN (**+43.49%** over baseline).
5. **Hardware-Ready INT8 Quantization (Exp E):** Folding BatchNorm into Conv2D and quantizing weights to symmetric per-channel INT8 achieves **4.00× memory compression** (`86.23 KB → 21.56 KB`) with negligible accuracy impact (`-0.32%` on combined impairments, `+0.11%` on clean AWGN).

---

## 4. PYNQ FPGA Verification Results

Verified using `matlab_amc/pynq_deploy/pynq_amc_inference.py` against `matlab_amc/exports/golden_test_vectors.json` (80 held-out impaired frames):

- **Agreement vs. MATLAB INT8:** **100.00%** (`80 / 80` frames identical)
- **Reference Latency:** `1.506 ms / frame`
- **Reference Throughput:** `663.9 frames / sec`

---

## 5. Generated Figures & Artifacts

| Artifact | Path | Description |
|---|---|---|
| Summary CSV | `matlab_amc/results/experiment_summary.csv` | Complete numerical results for Experiments A–D |
| Figure 1 | `matlab_amc/results/figures/fig1_constellation_calibration.png` | Raw impaired vs. Self-Calibrated constellations |
| Figure 2 | `matlab_amc/results/figures/fig2_accuracy_vs_snr.png` | Accuracy vs. SNR curves across all 4 test suites |
| Figure 3 | `matlab_amc/results/figures/fig3_robustness_bar.png` | Bar comparison of Experiments A–D |
| Figure 4 | `matlab_amc/results/figures/fig4_confusion_matrices.png` | Confusion matrices: Exp A vs. Exp D (Combined) |
| Figure 5 | `matlab_amc/results/figures/fig5_fp32_vs_int8.png` | FP32 (Exp D) vs. INT8 (Exp E) trade-off |
| Trained Models | `matlab_amc/models/ExpA_net.mat` … `ExpD_net.mat` | Saved MATLAB FP32 networks |
| INT8 Export | `matlab_amc/exports/amc_model_int8.json` & `.mat` | Fused Conv+BN INT8 weights & per-channel scales |
| Golden Vectors | `matlab_amc/exports/golden_test_vectors.json` & `.mat` | Verification I/Q inputs & MATLAB reference predictions |

---

## 6. Lab Execution Checklist (NI USRP-2920 + PYNQ FPGA)

### A. PYNQ FPGA Board
1. Copy `pynq_amc_inference.py`, `amc_model_int8.json`, and `golden_test_vectors.json` to `/home/xilinx/amc_deploy/` on the PYNQ board.
2. Run:
   ```bash
   python3 pynq_amc_inference.py
   ```
3. Confirm `100.00%` agreement against MATLAB INT8 golden vectors and record PYNQ ARM PS / PL latency and resource utilization (LUT, FF, DSP, BRAM).

### B. NI USRP-2920 SDR
1. In MATLAB R2026a, install **Communications Toolbox Support Package for USRP Radio** via **Home → Add-Ons**.
2. Set PC Gigabit Ethernet static IP to `192.168.10.1` (`255.255.255.0`), connect NI USRP-2920 (`192.168.10.2`), and verify with `findsdru`.
3. **RF Safety:** If cabling TX directly to RX via SMA, always insert at least a **30 dB RF attenuator**.
4. Run live classification:
   ```matlab
   cd('E:\PBL DCS\matlab_amc')
   run('sdr_usrp/usrp2920_realtime_classify.m')
   ```
   Or capture real labelled I/Q recordings:
   ```matlab
   run('sdr_usrp/usrp2920_capture_dataset.m')
   ```
