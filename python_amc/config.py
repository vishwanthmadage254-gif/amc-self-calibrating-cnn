"""Central configuration for the Python Self-Calibrating Quantized AMC CNN."""

from pathlib import Path
import numpy as np

SEED = 42

# Modulation classes & waveform parameters (exact match with MATLAB & NI USRP-2920)
MOD_CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM"]
NUM_CLASSES = len(MOD_CLASSES)

SPS = 8                 # Samples per symbol
SPF = 1024              # Samples per frame (128 symbols)
RRC_ROLLOFF = 0.35      # Root-raised cosine roll-off
RRC_SPAN = 4            # Filter span in symbols
FS = 200e3              # 200 kHz baseband rate (USRP-2920: 100 MHz / 500)
FC = 915e6              # 915 MHz center frequency

# Dataset parameters
SNR_RANGE = list(range(-6, 20, 2))  # -6 dB to +18 dB (13 points)
FRAMES_PER_MOD_PER_SNR = 120        # 4 * 13 * 120 = 6,240 frames
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Receiver impairments
DC_OFFSET_RANGE = (-0.25, 0.25)
GAIN_RANGE = (0.25, 3.00)
CFO_RANGE_HZ = (-150.0, 150.0)
PHASE_OFFSET_RANGE = (-np.pi, np.pi)

# Training hyperparameters
MAX_EPOCHS = 25
BATCH_SIZE = 64
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4

# Directories
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EXPORTS_DIR = ROOT_DIR / "exports"

for d in (DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR, EXPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
