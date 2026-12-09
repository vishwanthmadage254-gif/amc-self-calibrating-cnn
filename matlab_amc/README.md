# Self-Calibrating, Quantized CNN for Automatic Modulation Classification (MATLAB + NI USRP-2920 + PYNQ FPGA)

Complete MATLAB simulation, training, INT8 quantization, NI USRP-2920 SDR acquisition, and PYNQ FPGA verification pipeline for **BPSK, QPSK, 8-PSK, and 16-QAM**.

---

## Folder Structure

```text
matlab_amc/
├── config_amc.m                       # Central parameters (modulations, SNR, USRP-2920 fs/fc, impairments)
├── run_all_experiments.m              # One-click runner for Steps 1 -> 2 -> 3
├── step1_generate_dataset.m           # Phase 2: Generate clean, impairment-aware & 4 stress-test datasets
├── step2_train_experiments_ABCD.m     # Phase 3-4: Train & compare Experiments A, B, C, D + plots
├── step3_quantize_and_export_E.m      # Phase 5: BN folding, INT8 quantization, ONNX & PYNQ golden export
├── src/
│   ├── generate_modulated_frame.m     # RRC pulse-shaped BPSK / QPSK / 8PSK / 16QAM generator
│   ├── apply_channel_impairments.m    # AWGN + random phase + gain shift + I/Q DC offset + CFO
│   ├── self_calibrate_iq.m            # Core innovation: DC-offset removal + RMS norm (+ optional CFO)
│   ├── iq_to_tensor.m                 # Complex I/Q -> [1, 1024, 2, N] CNN tensor
│   ├── build_amc_cnn.m                # Compact FPGA-friendly CNN (~22k params, ~22 KB INT8)
│   └── evaluate_amc_model.m           # Accuracy, Accuracy-vs-SNR, confusion matrix, precision/recall, latency
├── sdr_usrp/
│   ├── usrp2920_capture_dataset.m     # Capture labelled I/Q frames from NI USRP-2920
│   ├── usrp2920_realtime_classify.m   # Live over-the-air classification with NI USRP-2920
│   └── usrp2920_tx_test_signal.m      # Optional TX script for a 2nd NI USRP-2920
└── pynq_deploy/
    └── pynq_amc_inference.py          # PYNQ board INT8 inference + MATLAB golden vector verification
```

---

## Step-by-Step Execution Guide

### Part 1: Run the Full MATLAB Simulation & Training (Today / Lab PC)
1. Open MATLAB (R2022b or newer with **Communications Toolbox** and **Deep Learning Toolbox**).
2. Set the Current Folder to `E:\PBL DCS\matlab_amc`.
3. Run:
   ```matlab
   run_all_experiments
   ```
   *(For a quick 1-minute smoke test first, set `fastMode = true` in `run_all_experiments.m`.)*
4. Generated outputs:
   - `results/experiment_summary.csv` — Side-by-side accuracy table for **Experiments A, B, C, D** across Clean, Gain Shift, DC Offset, and Combined Impairments.
   - `results/figures/fig1_constellation_calibration.png` — Raw impaired vs. Self-Calibrated constellations.
   - `results/figures/fig2_accuracy_vs_snr.png` — Accuracy vs. SNR curves across all 4 impairment regimes.
   - `results/figures/fig3_robustness_bar.png` — Bar comparison of Experiments A–D.
   - `results/figures/fig4_confusion_matrices.png` — Baseline (Exp A) vs. Self-Calibrated (Exp D) confusion matrices.
   - `results/figures/fig5_fp32_vs_int8.png` — FP32 (Exp D) vs. INT8 (Exp E) trade-off.
   - `exports/amc_model_int8.json`, `exports/amc_cnn_fp32.onnx`, and `exports/golden_test_vectors.json` — Ready for PYNQ FPGA.

### Part 2: Execute on PYNQ FPGA Board (Tomorrow)
1. Copy these three files onto your PYNQ board (e.g., `/home/xilinx/amc_deploy/`):
   - `pynq_deploy/pynq_amc_inference.py`
   - `exports/amc_model_int8.json`
   - `exports/golden_test_vectors.json`
2. SSH or open a Jupyter Terminal on PYNQ and run:
   ```bash
   python3 pynq_amc_inference.py
   ```
3. This verifies PYNQ INT8 predictions against MATLAB's golden test vectors and prints accuracy, MATLAB agreement %, latency (ms/frame), and throughput (frames/sec).
4. To accelerate the Conv layers in FPGA fabric (PL), compile `exports/amc_cnn_fp32.onnx` (or the fused INT8 weights in `amc_model_int8.json`) with **FINN / Vitis HLS** and pass your `.bit` bitstream path to `PynqAMCClassifier(..., bitstream_path="amc.bit")`.

### Part 3: Execute with NI USRP-2920 SDR (Tomorrow)
1. Install MATLAB's **Communications Toolbox Support Package for USRP Radio**.
2. Set your PC Ethernet adapter to static IP `192.168.10.1`, subnet `255.255.255.0`, and connect NI USRP-2920 (`192.168.10.2`) via Gigabit Ethernet.
3. Verify connectivity in MATLAB:
   ```matlab
   findsdru
   ```
4. **Safety check:** If connecting TX directly to RX with an SMA cable, **always insert at least a 30 dB RF attenuator**!
5. Run live classification:
   ```matlab
   run('sdr_usrp/usrp2920_realtime_classify.m')
   ```
   Or capture a labelled real-world USRP-2920 dataset:
   ```matlab
   run('sdr_usrp/usrp2920_capture_dataset.m')
   ```
