"""Configuration for Upgraded v2: 8-Class Multi-Fading Self-Calibrating AMC CNN."""

from pathlib import Path
import numpy as np

SEED = 42

# 8 Distinct Digital Modulation Classes (PSK, QAM, PAM, FSK)
# Note: 4FSK is used alongside PAM4 because unipolar 4ASK is mathematically
# identical to bipolar PAM4 after DC-offset removal + RMS normalization.
MOD_CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4", "2FSK", "4FSK"]
NUM_CLASSES = len(MOD_CLASSES)

SPS = 8
SPF = 1024
RRC_ROLLOFF_RANGE = (0.20, 0.50)  # Randomized roll-off (CSPB.ML.2018R2 style)
RRC_SPAN = 4
FS = 200e3                        # NI USRP-2920 compatible (100 MHz / 500)
FC = 915e6

# Dataset parameters: 8 * 13 * 120 = 12,480 unique transmissions
SNR_RANGE = list(range(-6, 20, 2))  # -6 dB to +18 dB (13 points)
FRAMES_PER_MOD_PER_SNR = 120
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Receiver & Channel Impairment Ranges
DC_OFFSET_RANGE = (-0.25, 0.25)
GAIN_RANGE = (0.25, 3.00)
CFO_RANGE_HZ = (-150.0, 150.0)
PHASE_OFFSET_RANGE = (-np.pi, np.pi)
RICIAN_K_DB = 4.0

# Training hyperparameters (upgraded CosineAnnealing + Label Smoothing)
MAX_EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 2.5e-3
WEIGHT_DECAY = 2e-4
LABEL_SMOOTHING = 0.05

# Output Directories
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EXPORTS_DIR = ROOT_DIR / "exports"

for d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, EXPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
