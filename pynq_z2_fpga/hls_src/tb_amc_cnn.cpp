#include <stdio.h>
#include "amc_cnn_accel.h"
#include "golden_vectors.h"

int main() {
    const char *names[4] = {"BPSK", "QPSK", "8PSK", "16QAM"};
    int match_count = 0;
    int correct_count = 0;

    printf("============================================================\n");
    printf(" Vivado HLS C-Simulation: Self-Calibrating INT8 AMC CNN\n");
    printf("============================================================\n");

    for (int f = 0; f < NUM_TB_FRAMES; f++) {
        float logits[AMC_NUM_CLASSES];
        amc_cnn_accel(tb_iq_in[f], logits);

        int pred = 0;
        for (int c = 1; c < AMC_NUM_CLASSES; c++) {
            if (logits[c] > logits[pred]) pred = c;
        }

        if (pred == tb_expected_pred[f]) match_count++;
        if (pred == tb_true_label[f])    correct_count++;

        printf("  Frame %2d | True: %-5s | Expected INT8: %-5s | HLS Pred: %-5s | %s\n",
               f, names[tb_true_label[f]], names[tb_expected_pred[f]], names[pred],
               (pred == tb_expected_pred[f]) ? "MATCH" : "MISMATCH");
    }

    printf("------------------------------------------------------------\n");
    printf(" Agreement vs Python/MATLAB INT8 : %d / %d (%.1f%%)\n",
           match_count, NUM_TB_FRAMES, 100.0f * match_count / NUM_TB_FRAMES);
    printf(" Classification Accuracy         : %d / %d (%.1f%%)\n",
           correct_count, NUM_TB_FRAMES, 100.0f * correct_count / NUM_TB_FRAMES);
    printf("============================================================\n");

    return (match_count == NUM_TB_FRAMES) ? 0 : 1;
}
