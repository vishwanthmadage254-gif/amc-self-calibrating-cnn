#include "amc_cnn_accel.h"
#include "amc_weights_int8.h"
#include <math.h>

// Ping-pong on-chip BRAM feature-map buffers (max footprint: 16 * 1024 = 16K floats = 64 KB)
// Fits cleanly inside PYNQ-Z2 Zynq-7020 on-chip BRAM (630 KB total).
static float buf_a[48][1024];
static float buf_b[48][1024];

// Generic fused INT8 Conv1D (k=8, asymmetric same padding: 3 left, 4 right) + ReLU + MaxPool1D(2)
template <int CIN, int COUT, int WIN>
void conv1d_int8_relu_pool(
    float in_buf[48][1024],
    float out_buf[48][1024],
    const int8_t weights[COUT][CIN][8],
    const float scales[COUT],
    const float biases[COUT]
) {
    const int WOUT = WIN / 2;

    LOOP_OC: for (int oc = 0; oc < COUT; oc++) {
        float sc = scales[oc];
        float bi = biases[oc];

        LOOP_W: for (int w_out = 0; w_out < WOUT; w_out++) {
            float max_val = 0.0f;  // Fused ReLU (clamp at 0)

            LOOP_P: for (int p = 0; p < 2; p++) {
                int w = w_out * 2 + p;
                float acc = 0.0f;

                LOOP_IC: for (int ic = 0; ic < CIN; ic++) {
                    #pragma HLS PIPELINE II=1
                    float mac8 = 0.0f;
                    LOOP_K: for (int k = 0; k < 8; k++) {
                        #pragma HLS UNROLL
                        int idx = w + k - 3;  // pad_left = 3, pad_right = 4
                        float x_val = (idx >= 0 && idx < WIN) ? in_buf[ic][idx] : 0.0f;
                        mac8 += x_val * (float)weights[oc][ic][k];
                    }
                    acc += mac8;
                }

                float val = acc * sc + bi;
                if (val > max_val) {
                    max_val = val;
                }
            }
            out_buf[oc][w_out] = max_val;
        }
    }
}

void amc_cnn_accel(const float *iq_in, float *logits_out) {
    #pragma HLS INTERFACE m_axi     port=iq_in      offset=slave bundle=gmem depth=2048
    #pragma HLS INTERFACE m_axi     port=logits_out offset=slave bundle=gmem depth=4
    #pragma HLS INTERFACE s_axilite port=iq_in      bundle=CTRL
    #pragma HLS INTERFACE s_axilite port=logits_out bundle=CTRL
    #pragma HLS INTERFACE s_axilite port=return     bundle=CTRL

    // -------------------------------------------------------------------------
    // Stage 1: Burst-read I/Q frame + On-Chip Receiver Self-Calibration
    //   iq_in[0..1023]    = I channel
    //   iq_in[1024..2047] = Q channel
    // -------------------------------------------------------------------------
    float sum_i = 0.0f;
    float sum_q = 0.0f;

    LOOP_LOAD: for (int n = 0; n < AMC_SPF; n++) {
        #pragma HLS PIPELINE II=1
        float vi = iq_in[n];
        float vq = iq_in[AMC_SPF + n];
        buf_a[0][n] = vi;
        buf_a[1][n] = vq;
        sum_i += vi;
        sum_q += vq;
    }

    float mean_i = sum_i * (1.0f / (float)AMC_SPF);
    float mean_q = sum_q * (1.0f / (float)AMC_SPF);

    float sum_sq = 0.0f;
    LOOP_DC: for (int n = 0; n < AMC_SPF; n++) {
        #pragma HLS PIPELINE II=1
        float di = buf_a[0][n] - mean_i;
        float dq = buf_a[1][n] - mean_q;
        buf_a[0][n] = di;
        buf_a[1][n] = dq;
        sum_sq += di * di + dq * dq;
    }

    float inv_rms = 1.0f / (sqrtf(sum_sq * (1.0f / (float)AMC_SPF)) + 1e-12f);
    LOOP_RMS: for (int n = 0; n < AMC_SPF; n++) {
        #pragma HLS PIPELINE II=1
        buf_a[0][n] *= inv_rms;
        buf_a[1][n] *= inv_rms;
    }

    // -------------------------------------------------------------------------
    // Stage 2: 4x Fused INT8 Conv1D + ReLU + MaxPool1D(2)
    // -------------------------------------------------------------------------
    conv1d_int8_relu_pool<2,  16, 1024>(buf_a, buf_b, conv1_w, conv1_scale, conv1_bias); // -> [16][512]
    conv1d_int8_relu_pool<16, 24,  512>(buf_b, buf_a, conv2_w, conv2_scale, conv2_bias); // -> [24][256]
    conv1d_int8_relu_pool<24, 32,  256>(buf_a, buf_b, conv3_w, conv3_scale, conv3_bias); // -> [32][128]
    conv1d_int8_relu_pool<32, 48,  128>(buf_b, buf_a, conv4_w, conv4_scale, conv4_bias); // -> [48][64]

    // -------------------------------------------------------------------------
    // Stage 3: Global Average Pooling (48 x 64 -> 48)
    // -------------------------------------------------------------------------
    float gap_vec[48];
    #pragma HLS ARRAY_PARTITION variable=gap_vec complete dim=1

    LOOP_GAP_C: for (int c = 0; c < 48; c++) {
        float s = 0.0f;
        LOOP_GAP_W: for (int w = 0; w < 64; w++) {
            #pragma HLS PIPELINE II=1
            s += buf_a[c][w];
        }
        gap_vec[c] = s * (1.0f / 64.0f);
    }

    // -------------------------------------------------------------------------
    // Stage 4: INT8 Fully Connected Layer (48 -> 4 Logits)
    // -------------------------------------------------------------------------
    LOOP_FC_OC: for (int oc = 0; oc < AMC_NUM_CLASSES; oc++) {
        float acc = 0.0f;
        LOOP_FC_IC: for (int ic = 0; ic < 48; ic++) {
            #pragma HLS PIPELINE II=1
            acc += gap_vec[ic] * (float)fc_out_w[oc][ic];
        }
        logits_out[oc] = acc * fc_out_scale[oc] + fc_out_bias[oc];
    }
}
