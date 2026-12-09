# Project Proposal and Implementation Roadmap

## Project Title

**Design and FPGA Implementation of a Self-Calibrating, Quantized CNN for Robust Automatic Modulation Classification Using SDR-Captured Signals**

## 1. Problem Statement

Conventional CNN-based Automatic Modulation Classification (AMC) systems can experience performance degradation when received signal conditions differ from those used during training.

Variations in receiver gain, I/Q DC offset, carrier-frequency offset, phase, noise, and channel conditions can change the received I/Q signal distribution and reduce classification reliability.

This project aims to develop a robust AMC system that compensates for selected receiver impairments before performing modulation classification, then deploys a quantized CNN for inference on a PYNQ FPGA.

## 2. Proposed Innovation

### Receiver Self-Calibration for Robust Modulation Classification

The proposed system introduces a lightweight signal self-calibration stage before CNN classification.

The calibration stage will:

1. **I/Q DC-offset removal:** Estimate and remove unwanted DC components introduced by the receiver.
2. **Amplitude normalization:** Reduce sensitivity to changes in receiver gain and signal amplitude.
3. **Frequency-offset compensation (extension):** Investigate and implement a suitable estimator and correction method if supported by the selected signal format and modulation set.
4. **Impairment-aware training:** Include representative noise and signal impairments during training to improve robustness.

The objective is to reduce dependence on fixed receiver conditions without requiring labelled calibration data or complete CNN retraining whenever receiver conditions change.

**Scope note:** DC-offset removal and amplitude normalization are the initial implementation targets. Frequency-offset compensation is an extension, not an assumed completed feature. The method must be validated to ensure it does not remove useful modulation information.

## 3. Proposed System Architecture

```text
RF Signal
   |
   v
SDR Signal Acquisition
   |
   v
I/Q Sample Extraction
   |
   v
Signal Preprocessing
   |
   v
Self-Calibration Module
   |-- I/Q DC-offset removal
   |-- Amplitude normalization
   |-- Optional frequency-offset compensation
   |
   v
CNN-Based Modulation Classification
   |
   v
INT8 Quantization
   |
   v
PYNQ FPGA Deployment
   |
   v
Predicted Modulation Class
```

The exact division of work between the PYNQ Processing System (ARM) and Programmable Logic (FPGA fabric) will be decided after profiling. The initial goal is to accelerate CNN inference in the FPGA fabric.

## 4. Implementation Roadmap

### Phase 1: SDR Signal Acquisition

- Configure the available SDR receiver.
- Select a manageable set of digital modulation schemes (for example, BPSK, QPSK, 8PSK and 16-QAM).
- Capture I/Q samples under documented receiver settings.
- Record sample rate, centre frequency, gain and other relevant acquisition settings.
- Label and organize the captured dataset.
- Keep separate captures or recording sessions for training and testing where possible.

**Output:** A labelled, documented SDR-captured I/Q dataset.

### Phase 2: MATLAB Signal Processing and Dataset Preparation

- Inspect and visualize I/Q samples and constellation diagrams.
- Segment samples into fixed-length input windows.
- Apply appropriate preprocessing.
- Create controlled test cases with different SNR levels and selected receiver impairments.
- Split data into training, validation and test sets without allowing overlapping windows from the same recording to leak across splits.
- Document all preprocessing parameters.

**Output:** Reproducible training, validation and test datasets.

### Phase 3: Baseline CNN Development

- Design a CNN architecture in MATLAB.
- Train the baseline model using the captured dataset.
- Evaluate performance on a held-out test set.
- Generate confusion matrices and accuracy-versus-SNR plots.
- Record model size, inference time and training configuration.

**Output:** A trained baseline CNN and reference performance results.

### Phase 4: Innovation Implementation

- Implement I/Q DC-offset estimation and correction.
- Implement amplitude normalization.
- Apply the same calibration procedure consistently during training, validation and inference.
- Create controlled test sets with receiver gain and DC-offset variations.
- Investigate frequency-offset estimation and compensation as an extension.
- Compare the calibrated and uncalibrated systems under identical test conditions.
- Use impairment-aware training as a separate experiment so its benefit can be measured independently.

**Output:** A validated self-calibration front end and comparative robustness results.

### Phase 5: Model Quantization

- Convert the trained CNN to INT8 using a suitable quantization workflow.
- Evaluate the accuracy difference between FP32 and INT8.
- Measure model memory requirements.
- Check whether the quantized operators are supported by the chosen FPGA implementation flow.
- Optimize the model if required.

**Output:** An INT8 model suitable for the selected PYNQ deployment approach.

### Phase 6: PYNQ FPGA Deployment

- Set up the PYNQ development environment.
- Select an implementation approach for CNN inference (for example, a supported quantized inference flow or a custom accelerator).
- Implement and test the CNN inference pipeline.
- Integrate the calibration stage, placing it in the ARM processor or FPGA fabric based on resource and latency measurements.
- Transfer I/Q input data to the inference pipeline.
- Verify FPGA predictions against MATLAB results.

**Output:** A working PYNQ-based modulation-classification demonstration.

### Phase 7: Performance Evaluation

Compare the baseline and proposed systems using:

- Classification accuracy and per-class precision/recall.
- Confusion matrices.
- Accuracy under different SNR conditions.
- Accuracy under receiver gain variations.
- Accuracy under I/Q DC-offset variations.
- Frequency-offset robustness, if implemented.
- FP32 versus INT8 accuracy and model size.
- FPGA inference latency and throughput.
- FPGA resource utilization (LUT, FF, DSP and BRAM).
- Power consumption, if suitable measurement facilities are available.

**Output:** A documented experimental comparison demonstrating where calibration helps, where it does not, and what hardware cost it introduces.

## 5. Experimental Design

Use controlled comparisons so that the effect of each proposed feature can be identified.

| Experiment | System configuration | Purpose |
|---|---|---|
| A | Baseline preprocessing + FP32 CNN | Establish reference performance |
| B | Self-calibration + same FP32 CNN | Measure calibration benefit |
| C | Impairment-aware training + baseline preprocessing | Measure training augmentation benefit |
| D | Self-calibration + impairment-aware training | Measure combined benefit |
| E | INT8 version of the selected model | Measure quantization trade-off |
| F | PYNQ implementation | Measure hardware performance |

For fair comparison, use the same held-out test recordings and modulation classes. Report results separately for each impairment and SNR condition rather than reporting only one overall accuracy value.

## 6. Expected Outcome

A working SDR-based automatic modulation-classification system that:

- Identifies the selected digital modulation schemes.
- Uses a self-calibration stage to mitigate selected receiver impairments.
- Demonstrates classification robustness under controlled changes in signal conditions.
- Uses an INT8 CNN for resource-conscious inference.
- Demonstrates hardware-based inference on the PYNQ FPGA.
- Reports accuracy, latency and FPGA resource utilization.

## 7. Main Research Contribution

The intended contribution is the design and experimental evaluation of a lightweight receiver self-calibration front end integrated with a quantized CNN for SDR-based automatic modulation classification.

The project will investigate whether correcting selected receiver impairments before classification improves generalization to changed receiver conditions, and whether the resulting system can be deployed within the resource and latency constraints of the selected PYNQ FPGA.

**Novelty claim to validate:** DC-offset correction, amplitude normalization, impairment-aware training and FPGA-based AMC are not individually new ideas. The project should claim novelty only after a focused literature review establishes what is distinct about its combination, implementation choices, dataset, evaluation protocol or measured hardware trade-offs.
