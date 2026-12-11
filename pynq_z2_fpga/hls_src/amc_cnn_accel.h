#ifndef AMC_CNN_ACCEL_H
#define AMC_CNN_ACCEL_H

#include <stdint.h>

#define AMC_SPF         1024
#define AMC_NUM_CLASSES 4

// Top-level synthesizable Vivado HLS / Vitis HLS accelerator for PYNQ-Z2 (xc7z020clg400-1)
// Performs:
//   1. On-chip Receiver Self-Calibration (I/Q DC-offset removal + RMS normalization)
//   2. 4x Fused INT8 Conv1D (k=8, same pad) + ReLU + MaxPool1D(2)
//   3. Global Average Pooling + INT8 Fully Connected (48 -> 4 logits)
void amc_cnn_accel(const float *iq_in, float *logits_out);

#endif // AMC_CNN_ACCEL_H
