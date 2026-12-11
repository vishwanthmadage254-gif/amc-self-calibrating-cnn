"""Signal generation, channel/receiver impairment simulation, and self-calibration."""

import numpy as np
from scipy.signal import upfirdn
import config as cfg


def rrc_filter(rolloff: float, span: int, sps: int) -> np.ndarray:
    """Root-Raised Cosine (RRC) filter matching MATLAB rcosdesign(rolloff, span, sps, 'sqrt')."""
    n = span * sps
    t = np.arange(-n // 2, n // 2 + 1, dtype=np.float64) / sps
    h = np.zeros_like(t)

    for i, ti in enumerate(t):
        if ti == 0.0:
            h[i] = (1.0 + rolloff * (4.0 / np.pi - 1.0))
        elif abs(abs(4.0 * rolloff * ti) - 1.0) < 1e-12:
            h[i] = (rolloff / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * rolloff))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * rolloff))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - rolloff)) + 4.0 * rolloff * ti * np.cos(
                np.pi * ti * (1.0 + rolloff)
            )
            den = np.pi * ti * (1.0 - (4.0 * rolloff * ti) ** 2)
            h[i] = num / den

    h /= np.sqrt(np.sum(h ** 2))
    return h


_RRC_TAPS = rrc_filter(cfg.RRC_ROLLOFF, cfg.RRC_SPAN, cfg.SPS)


def _gray_psk_symbols(m: int, n_sym: int, phase_offset: float, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, m, size=n_sym)
    gray = idx ^ (idx >> 1)
    angles = 2.0 * np.pi * gray / m + phase_offset
    return np.exp(1j * angles)


def _qam16_symbols(n_sym: int, rng: np.random.Generator) -> np.ndarray:
    levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
    i_sym = rng.choice(levels, size=n_sym)
    q_sym = rng.choice(levels, size=n_sym)
    syms = (i_sym + 1j * q_sym) / np.sqrt(10.0)  # Unit average power
    return syms


def generate_modulated_frame(mod_type: str, rng: np.random.Generator) -> np.ndarray:
    """Generate one unit-RMS pulse-shaped complex baseband frame of length cfg.SPF."""
    n_sym = int(np.ceil(cfg.SPF / cfg.SPS)) + 2 * cfg.RRC_SPAN + 4

    if mod_type == "BPSK":
        syms = _gray_psk_symbols(2, n_sym, 0.0, rng)
    elif mod_type == "QPSK":
        syms = _gray_psk_symbols(4, n_sym, np.pi / 4.0, rng)
    elif mod_type == "8PSK":
        syms = _gray_psk_symbols(8, n_sym, 0.0, rng)
    elif mod_type == "16QAM":
        syms = _qam16_symbols(n_sym, rng)
    else:
        raise ValueError(f"Unsupported modulation: {mod_type}")

    shaped = upfirdn(_RRC_TAPS, syms, up=cfg.SPS)
    delay = cfg.RRC_SPAN * cfg.SPS
    start = delay + int(rng.integers(0, cfg.SPS))
    frame = shaped[start : start + cfg.SPF]
    frame = frame / (np.sqrt(np.mean(np.abs(frame) ** 2)) + 1e-12)
    return frame.astype(np.complex64)


def apply_channel_impairments(
    tx_frame: np.ndarray, snr_db: float, mode: str, rng: np.random.Generator
) -> np.ndarray:
    """Apply AWGN + random phase + optional gain, DC offset, and CFO."""
    x = tx_frame.astype(np.complex128)
    n = len(x)
    t = np.arange(n, dtype=np.float64) / cfg.FS

    # 1. Random carrier phase
    phase = rng.uniform(*cfg.PHASE_OFFSET_RANGE)
    x = x * np.exp(1j * phase)

    # 2. CFO (combined mode)
    if mode == "combined":
        cfo = rng.uniform(*cfg.CFO_RANGE_HZ)
        x = x * np.exp(1j * 2.0 * np.pi * cfo * t)

    # 3. AWGN at target SNR
    sig_power = np.mean(np.abs(x) ** 2)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = np.sqrt(noise_power / 2.0) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    x = x + noise

    # 4. Receiver gain variation
    if mode in ("gain", "combined"):
        log_g = rng.uniform(np.log(cfg.GAIN_RANGE[0]), np.log(cfg.GAIN_RANGE[1]))
        x = np.exp(log_g) * x

    # 5. Receiver I/Q DC offset
    if mode in ("dc", "combined"):
        dc_i = rng.uniform(*cfg.DC_OFFSET_RANGE)
        dc_q = rng.uniform(*cfg.DC_OFFSET_RANGE)
        x = x + (dc_i + 1j * dc_q)

    return x.astype(np.complex64)


def self_calibrate_iq(iq_frames: np.ndarray) -> np.ndarray:
    """
    Receiver Self-Calibration front-end (matches MATLAB self_calibrate_iq.m):
      1. Subtract per-frame complex mean (I/Q DC offset removal).
      2. Divide by per-frame RMS amplitude (gain normalization).
    Input : [N, SPF] complex64
    Output: [N, SPF] complex64
    """
    x = iq_frames.astype(np.complex128)
    x = x - np.mean(x, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(np.abs(x) ** 2, axis=1, keepdims=True)) + 1e-12
    return (x / rms).astype(np.complex64)


def iq_to_tensor_np(iq_frames: np.ndarray, apply_calibration: bool) -> np.ndarray:
    """Convert [N, SPF] complex frames to [N, 2, SPF] float32 tensor (I, Q channels)."""
    proc = self_calibrate_iq(iq_frames) if apply_calibration else iq_frames
    return np.stack([proc.real, proc.imag], axis=1).astype(np.float32)
