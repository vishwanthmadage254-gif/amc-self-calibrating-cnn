# Viva & Presentation Study Guide — Self-Calibrating Quantized AMC CNN
*Plain-English crash course so you can explain every single part of your project with 100% confidence.*

---

## 1. What is Automatic Modulation Classification (AMC)?
- In wireless communication, a transmitter encodes bits (`0`s and `1`s) onto a radio wave by changing its **amplitude**, **phase**, or **frequency**:
  - **BPSK / QPSK / 8-PSK:** Changes **phase** (2, 4, or 8 points on a circle).
  - **16-QAM / 64-QAM:** Changes **both amplitude and phase** (4×4 or 8×8 grid).
  - **PAM4:** Changes **amplitude** along one axis (4 levels: `-3, -1, +1, +3`).
  - **2-FSK / 4-FSK:** Changes **frequency** (2 or 4 frequency tones).
- Normally, a receiver must *already know* which modulation was used before it can demodulate the bits.
- **AMC** lets the receiver **automatically detect the modulation scheme** just by looking at the raw received baseband **I/Q samples** (`I` = In-phase / real part, `Q` = Quadrature / imaginary part) — like recognizing a song's genre from 1,024 audio samples!

---

## 2. What Problem Did We Solve?
- A standard **Convolutional Neural Network (CNN)** trained on clean signals learns where the constellation points sit (e.g., around radius `1.0` centered at `(0, 0)`).
- On a **real radio / SDR receiver**, hardware conditions constantly change:
  1. **Receiver Gain shift (`0.25×` to `3.0×`):** Shrinks or blows up the entire constellation.
  2. **I/Q DC Offset (`±0.25`):** Pushes the entire constellation off-center away from `(0, 0)` (caused by local oscillator leakage in real mixers).
  3. **Carrier Frequency Offset (CFO, `±150 Hz`):** Slowly spins the constellation around the origin.
  4. **Multipath Fading (Rayleigh / Rician):** Signal bounces off walls/buildings and arrives as delayed copies, smearing the constellation.
- **Result:** When we tested a normal **Baseline CNN (Exp A)** under these impairments, accuracy **crashed from `91.1%` down to `47.5%`** (4-class) and from **`85.1%` down to `31.7%`** (8-class)!

---

## 3. Our Core Innovation: Unsupervised Receiver Self-Calibration
Instead of retraining a huge CNN every time receiver gain or DC offset changes, we place a **2-line mathematical front-end** right before the CNN:

1. **Stage 1 — I/Q DC-Offset Removal:**
   `x_dc = x - mean(x)`
   *(Because modulated signals have zero average over 1,024 samples, any non-zero mean IS the receiver's DC offset — subtracting it snaps the constellation back to `(0, 0)`!)*
2. **Stage 2 — RMS Amplitude Normalization:**
   `x_cal = x_dc / sqrt(mean(|x_dc|²))`
   *(Dividing by the frame's Root-Mean-Square amplitude forces the signal back to exact unit power `1.0`, completely cancelling any receiver gain change!)*

- **Why is this powerful?** It needs **zero training labels**, **zero neural network parameters**, and **zero retraining** — yet recovers **+42% to +49% accuracy** instantly!

---

## 4. How Does Our CNN Work? (Layer by Layer)
- **Input:** `1,024` complex I/Q samples stacked as 2 channels `[I, Q]` (`shape: [1, 1024, 2]`).
  *(Each frame has 128 symbols × 8 samples/symbol, shaped with a Root-Raised Cosine (RRC) filter to match real SDR waveforms.)*
- **4 Conv Blocks (v1) / 5 Conv Blocks (v2):**
  - `Conv1D (kernel = 8)`: Slides an 8-sample (= 1 full symbol!) window across I & Q to extract local phase transitions, amplitude jumps, and frequency slopes.
  - `BatchNorm + ReLU`: Stabilizes training and adds non-linearity.
  - `MaxPool (stride 2)`: Halves the length (`1024 → 512 → 256 → 128 → 64`), keeping the strongest features while shrinking compute.
- **Global Average Pooling (GAP):** Averages each channel across time (`48 × 64 → 48` numbers).
  - *Why GAP instead of Flatten?* Flattening `48 × 64 = 3,072` into a Dense layer would blow up memory by 10×! GAP keeps our entire 4-class model at just **22,076 parameters**.
- **Fully Connected + Softmax:** Maps those 48 features to 4 (or 8) class probabilities.

---

## 5. What Is INT8 Quantization & BatchNorm Folding?
- Normally, neural network weights are stored as **FP32** (32-bit floating-point = **4 bytes** per weight).
- On an FPGA like **PYNQ-Z2 (Zynq-7020)**, floating-point multipliers use lots of DSP slices and BRAM.
- **Step 1 — BatchNorm Folding:** At inference time, BatchNorm is just a linear multiply + add, so we mathematically merge it directly into the Conv weights (`W_fused`, `b_fused`). Now the FPGA needs **zero BatchNorm hardware**!
- **Step 2 — Symmetric Per-Channel INT8 Quantization:**
  - For each output channel `c`, find its max weight `max(|W_c|)`, compute scale `s_c = max(|W_c|) / 127`, and round weights to **8-bit signed integers (`-127` to `+127`, 1 byte each)**.
  - **Result:** **4.0× smaller memory** (`86.2 KB → 21.6 KB` for 4-class; `472.6 KB → 117.6 KB` for 8-class) with **<0.4% accuracy loss** — easily fitting inside PYNQ-Z2's **630 KB** on-chip BRAM!

---

## 6. Understanding Your Experimental Story (Experiments A–E)
Explain the 5 controlled experiments like a scientist:
- **Exp A (Baseline + Clean Train):** `91.1%` clean → **`47.5%`** combined impairments *(proves the problem)*.
- **Exp B (Self-Cal + Clean Train):** **`89.6%`** combined *(proves Self-Calibration alone gives +42.1% WITHOUT retraining!)*.
- **Exp C (Baseline + Impairment Train):** Only **`78.1%`** combined *(proves data augmentation alone is NOT enough and hurts clean accuracy)*.
- **Exp D (Self-Cal + Impairment Train):** **`91.03%`** combined *(best FP32 model: +43.5% over baseline!)*.
- **Exp E (INT8 Quantized):** **`90.71%`** combined in **`21.6 KB`** *(proves 4× compression keeps accuracy intact)*.
- **Upgraded v2 (8-Class Multi-Fading):** Under Rayleigh/Rician fading + variable RRC roll-off + gain + DC + CFO, Baseline collapsed to **`31.7%`**, while our INT8 CNN reached **`80.9%` across all SNRs** and **`89.3%` at SNR ≥ 10 dB** (`+54.7%` recovery)!

---

## 7. What Is Happening on the PYNQ-Z2 Board?
- The **PYNQ-Z2** has a **Xilinx Zynq-7020 SoC** with two parts on one chip:
  1. **PS (Processing System):** Dual-core ARM Cortex-A9 CPU running Ubuntu Linux + Python (`169.254.238.99`).
  2. **PL (Programmable Logic):** Artix-7 FPGA fabric (`53,200 LUTs, 220 DSPs, 630 KB BRAM`).
- **Right now in your live demo (`http://169.254.238.99:5000`):**
  - The **PYNQ-Z2 ARM PS** runs the live RF waveform generator, Self-Calibration, and the exact **INT8 CNN** (`21.6 KB` / `117.6 KB`).
  - The **FPGA PL (`BaseOverlay`)** drives the physical onboard hardware LEDs (`LD0–LD3` = predicted class, RGB `LD4` = Green if correct / Red if fooled).
  - We also wrote & C-Sim verified (`12/12 = 100% match`) the **custom Vivado HLS C++ FPGA accelerator (`amc_cnn_accel.cpp`)** + Vivado bitstream Tcl so the entire CNN can be synthesized into the PL fabric on a lab Vivado PC.

---

## 8. Top 8 Viva Questions & Exact Winning Answers

1. **Q: Why did you use 4FSK instead of 4ASK in your 8-class model?**
   > **A:** Unipolar 4ASK has levels `{0, 1, 2, 3}`. Once our receiver removes DC offset (`x - mean(x)`) and normalizes RMS power, `{0, 1, 2, 3}` becomes mathematically identical to bipolar PAM4 (`{-3, -1, +1, +3}`). Replacing 4ASK with 4FSK ensures all 8 classes remain mathematically distinct after self-calibration.

2. **Q: Why not just train the CNN with more impaired data (Exp C) instead of adding Self-Calibration?**
   > **A:** We tested that exact hypothesis in Experiment C! Training on impaired raw data alone only reached `78.1%` and degraded clean accuracy to `77.8%`, whereas adding our zero-parameter Self-Calibration (Exp D) reached `91.03%` — a `+12.9%` improvement with virtually zero compute cost.

3. **Q: Doesn't DC-offset removal destroy useful modulation information?**
   > **A:** No, for symmetric zero-mean digital modulations (BPSK, QPSK, 8-PSK, 16/64-QAM, PAM4, FSK), the transmitted baseband signal has zero theoretical mean over a 128-symbol window. Therefore, the measured frame mean estimates the receiver's hardware DC bias without distorting the constellation geometry.

4. **Q: How did you prevent data leakage between training and test sets?**
   > **A:** Every single frame in Train (70%), Validation (15%), and Test (15%) is generated from an independent random bit sequence, random symbol timing phase, and random carrier phase — there are zero overlapping sliding windows across splits.

5. **Q: Why is your model only 21.6 KB? Most CNNs are megabytes!**
   > **A:** Two hardware-aware design choices: (1) using **Global Average Pooling (GAP)** instead of a huge flattened Fully Connected layer keeps the parameter count at just 22,076, and (2) **BatchNorm folding + INT8 quantization** cuts each weight from 4 bytes to 1 byte (4× smaller).

6. **Q: How do you know the Python, MATLAB, HLS C++, and PYNQ-Z2 models are identical?**
   > **A:** We exported stratified golden verification vectors (`80` v1 frames, `120` v2 frames) and verified **100.00% exact prediction agreement** across all four platforms (`80/80`, `120/120`, and `12/12` in HLS C-Sim).

7. **Q: How do I know the live web dashboard is really running on the PYNQ-Z2 and not your laptop?**
   > **A:** Three proofs: (1) It is served from the PYNQ-Z2's IP (`169.254.238.99:5000`), not `localhost`; (2) clicking any modulation or toggling Self-Calibration physically changes LEDs `LD0–LD3` and RGB `LD4` on the PYNQ-Z2 board via `BaseOverlay`; (3) unplugging the Ethernet cable immediately stops the dashboard.

8. **Q: Why does accuracy drop at very low SNR (below 0 dB), especially for 16-QAM vs 64-QAM?**
   > **A:** At negative SNRs, AWGN noise variance exceeds the signal power, causing neighboring constellation points in dense grids like 16-QAM and 64-QAM to overlap physically — this is a fundamental Shannon/SNR limit, not a bug in the classifier.
