"""
Stage 3: simulate bad conditions on real test data, to measure how each verifier degrades.

Face (camera):
  - low_light: fewer photons reach the sensor. A phone camera brightens the picture again
    (auto-exposure / gain), which amplifies the sensor noise. Simple physical model: photon
    (shot) noise + read noise, applied in linear light, then brightened back.
  - motion_blur: the phone or the user moves during the exposure (e.g. walking).
Voice (microphone):
  - mix_noise: real background noise (DEMAND recordings) added at a chosen signal-to-noise ratio.

Assumptions (stated so the numbers can be interpreted):
  - LFW photos correspond to a well-lit indoor scene of REFERENCE_LUX (300 lux, typical office).
  - At that light, a white pixel collects FULL_WELL_AT_REFERENCE photo-electrons; read noise is
    READ_NOISE electrons. These are typical small-sensor values, so the lux axis is approximate.
  - Speech reaches the phone at SPEECH_DB_SPL (65 dB, normal voice near the phone), so the ambient
    noise level is SPEECH_DB_SPL - SNR. This links SNR to the paper's noise limit (60 dB).

In every experiment only the *login* sample of a pair is degraded: users enrol once in good
conditions and then log in wherever they are.
"""
import numpy as np

REFERENCE_LUX = 300.0
FULL_WELL_AT_REFERENCE = 2000.0
READ_NOISE = 3.0
SPEECH_DB_SPL = 65.0


def srgb_to_linear(x):
    x = np.asarray(x, dtype=np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.round(y * 255.0), 0, 255).astype(np.uint8)


def low_light(img: np.ndarray, lux: float, rng: np.random.Generator) -> np.ndarray:
    """
    The photo as a phone would capture it at `lux` instead of REFERENCE_LUX.
    img: (H, W, 3) uint8. Returns uint8 of the same shape. Brightness is restored (auto-gain),
    so darker scenes come out noisier rather than black.
    """
    full_well = FULL_WELL_AT_REFERENCE * lux / REFERENCE_LUX
    electrons = srgb_to_linear(img) * full_well
    noisy = rng.poisson(electrons).astype(np.float32) + rng.normal(0, READ_NOISE, electrons.shape)
    return linear_to_srgb(noisy / full_well)


def motion_blur(img: np.ndarray, length: int) -> np.ndarray:
    """Horizontal motion blur over `length` pixels (0 or 1 = unchanged). img: (H, W, 3) uint8."""
    if length <= 1:
        return img
    x = img.astype(np.float32)
    pad = np.pad(x, ((0, 0), (length // 2, length - 1 - length // 2), (0, 0)), mode="edge")
    c = np.cumsum(np.pad(pad, ((0, 0), (1, 0), (0, 0))), axis=1)
    out = (c[:, length:] - c[:, :-length]) / length        # moving average along each row
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def mix_noise(speech: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """
    Speech plus background noise at `snr_db` (speech power / noise power, in dB). The noise clip is
    repeated if shorter than the speech and starts at a random point.
    """
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))) + 1)
    start = int(rng.integers(0, len(noise) - len(speech) + 1))
    segment = noise[start:start + len(speech)].astype(np.float32)
    scale = rms(speech) / max(rms(segment), 1e-12) / (10 ** (snr_db / 20))
    mixed = speech + scale * segment
    peak = float(np.abs(mixed).max())
    return (mixed / peak * 0.99 if peak > 1.0 else mixed).astype(np.float32)     # avoid clipping


def ambient_db(snr_db: float) -> float:
    """Approximate ambient noise level (dB SPL) for a given SNR, assuming speech at SPEECH_DB_SPL."""
    return SPEECH_DB_SPL - snr_db
