"""
Upgraded 8-Class Signal Generator & Multi-Fading Channel Simulator (v2)
Inspired by HisarMod2019.1 (Rayleigh + Rician fading) & CSPB.ML.2018R2 (variable roll-off).
Classes: BPSK, QPSK, 8PSK, 16QAM, 64QAM, PAM4, 2FSK, 4FSK
"""

import numpy as np
from scipy.signal import upfirdn
import config_v2 as cfg


def rrc_filter(rolloff: float, span: int, sps: int) -> np.ndarray:
    n = span * sps
    t = np.arange(-n // 2, n // 2 + 1, dtype=np.float64) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti == 0.0:
            h[i] = 1.0 + rolloff * (4.0 / np.pi - 1.0)
        elif abs(abs(4.0 * rolloff * ti) - 1.0) < 1e-12:
            h[i] = (rolloff / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * rolloff))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * rolloff))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - rolloff)) + 4.0 * rolloff * ti * np.cos(np.pi * ti * (1.0 + rolloff))
            den = np.pi * ti * (1.0 - (4.0 * rolloff * ti) ** 2)
            h[i] = num / den
    return h / np.sqrt(np.sum(h ** 2))


# Precompute 7 RRC filters across [0.20, 0.50] for fast randomized pulse shaping
_RRC_BANK = [
    rrc_filter(r, cfg.RRC_SPAN, cfg.SPS)
    for r in np.linspace(cfg.RRC_ROLLOFF_RANGE[0], cfg.RRC_ROLLOFF_RANGE[1], 7)
]


def _gray_psk(m: int, n_sym: int, phase_off: float, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, m, size=n_sym)
    gray = idx ^ (idx >> 1)
    return np.exp(1j * (2.0 * np.pi * gray / m + phase_off))


def _qam(m: int, n_sym: int, rng: np.random.Generator) -> np.ndarray:
    side = int(np.sqrt(m))
    levels = np.arange(-(side - 1), side, 2, dtype=np.float64)
    i_s = rng.choice(levels, size=n_sym)
    q_s = rng.choice(levels, size=n_sym)
    syms = i_s + 1j * q_s
    return syms / np.sqrt(np.mean(levels ** 2) * 2.0)


def _pam4(n_sym: int, rng: np.random.Generator) -> np.ndarray:
    levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64) / np.sqrt(5.0)
    return rng.choice(levels, size=n_sym).astype(np.complex128)


def _cpfsk(m: int, n_sym: int, rng: np.random.Generator) -> np.ndarray:
    """Continuous-phase M-FSK (2FSK / 4FSK) with modulation index h=0.75."""
    levels = np.arange(-(m - 1), m, 2, dtype=np.float64)  # {-1,+1} or {-3,-1,+1,+3}
    syms = rng.choice(levels, size=n_sym)
    # Repeat each symbol for SPS samples and integrate instantaneous frequency
    freq_seq = np.repeat(syms, cfg.SPS)
    h_idx = 0.75 / (m / 2.0)  # Keep occupied bandwidth realistic
    phase = np.cumsum(np.pi * h_idx * freq_seq / cfg.SPS)
    return np.exp(1j * phase)


def generate_modulated_frame(mod_type: str, rng: np.random.Generator) -> np.ndarray:
    n_sym = int(np.ceil(cfg.SPF / cfg.SPS)) + 2 * cfg.RRC_SPAN + 4

    if mod_type in ("2FSK", "4FSK"):
        m = 2 if mod_type == "2FSK" else 4
        sig = _cpfsk(m, n_sym, rng)
        start = int(rng.integers(0, cfg.SPS))
        frame = sig[start : start + cfg.SPF]
    else:
        if mod_type == "BPSK":
            syms = _gray_psk(2, n_sym, 0.0, rng)
        elif mod_type == "QPSK":
            syms = _gray_psk(4, n_sym, np.pi / 4.0, rng)
        elif mod_type == "8PSK":
            syms = _gray_psk(8, n_sym, 0.0, rng)
        elif mod_type == "16QAM":
            syms = _qam(16, n_sym, rng)
        elif mod_type == "64QAM":
            syms = _qam(64, n_sym, rng)
        elif mod_type == "PAM4":
            syms = _pam4(n_sym, rng)
        else:
            raise ValueError(f"Unsupported modulation: {mod_type}")

        taps = _RRC_BANK[int(rng.integers(0, len(_RRC_BANK)))]
        shaped = upfirdn(taps, syms, up=cfg.SPS)
        delay = cfg.RRC_SPAN * cfg.SPS
        start = delay + int(rng.integers(0, cfg.SPS))
        frame = shaped[start : start + cfg.SPF]

    frame = frame / (np.sqrt(np.mean(np.abs(frame) ** 2)) + 1e-12)
    return frame.astype(np.complex64)


def _apply_multipath_fading(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply 3-tap Rayleigh or Rician multipath fading (HisarMod2019.1 inspired)."""
    pdp = np.array([1.0, 0.35, 0.12], dtype=np.float64)
    pdp /= np.sum(pdp)
    taps = np.sqrt(pdp / 2.0) * (rng.standard_normal(3) + 1j * rng.standard_normal(3))

    if rng.random() < 0.5:
        # Rician: add LOS component to tap 0
        k_lin = 10.0 ** (cfg.RICIAN_K_DB / 10.0)
        los = np.sqrt(k_lin / (k_lin + 1.0)) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        taps[0] = los + np.sqrt(1.0 / (k_lin + 1.0)) * taps[0]

    taps /= np.sqrt(np.sum(np.abs(taps) ** 2)) + 1e-12
    y = np.convolve(x, taps, mode="same")
    return y


def apply_channel_impairments(
    tx_frame: np.ndarray, snr_db: float, mode: str, rng: np.random.Generator
) -> np.ndarray:
    """
    Modes:
      'clean'    : AWGN + random phase
      'fading'   : Rayleigh/Rician multipath fading + AWGN + random phase
      'gain'     : AWGN + random phase + receiver gain shift
      'dc'       : AWGN + random phase + receiver I/Q DC offset
      'combined' : Rayleigh/Rician fading + AWGN + phase + CFO + gain + DC offset
    """
    x = tx_frame.astype(np.complex128)
    n = len(x)
    t = np.arange(n, dtype=np.float64) / cfg.FS

    # 1. Multipath Fading
    if mode in ("fading", "combined"):
        x = _apply_multipath_fading(x, rng)

    # 2. Random carrier phase
    x = x * np.exp(1j * rng.uniform(*cfg.PHASE_OFFSET_RANGE))

    # 3. CFO
    if mode == "combined":
        cfo = rng.uniform(*cfg.CFO_RANGE_HZ)
        x = x * np.exp(1j * 2.0 * np.pi * cfo * t)

    # 4. AWGN at target SNR
    sig_power = np.mean(np.abs(x) ** 2)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = np.sqrt(noise_power / 2.0) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    x = x + noise

    # 5. Receiver gain shift
    if mode in ("gain", "combined"):
        log_g = rng.uniform(np.log(cfg.GAIN_RANGE[0]), np.log(cfg.GAIN_RANGE[1]))
        x = np.exp(log_g) * x

    # 6. Receiver I/Q DC offset
    if mode in ("dc", "combined"):
        dc_i = rng.uniform(*cfg.DC_OFFSET_RANGE)
        dc_q = rng.uniform(*cfg.DC_OFFSET_RANGE)
        x = x + (dc_i + 1j * dc_q)

    return x.astype(np.complex64)


def self_calibrate_iq(iq_frames: np.ndarray) -> np.ndarray:
    """Receiver Self-Calibration: I/Q DC-offset removal + RMS normalization."""
    x = iq_frames.astype(np.complex128)
    x = x - np.mean(x, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(np.abs(x) ** 2, axis=1, keepdims=True)) + 1e-12
    return (x / rms).astype(np.complex64)


def iq_to_tensor_np(iq_frames: np.ndarray, apply_calibration: bool) -> np.ndarray:
    proc = self_calibrate_iq(iq_frames) if apply_calibration else iq_frames
    return np.stack([proc.real, proc.imag], axis=1).astype(np.float32)
