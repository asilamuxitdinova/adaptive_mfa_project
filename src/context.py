"""
Stage 4: context sensing, i.e. what the phone can tell about the user's situation.

Light (lux) and noise level (dB) are read directly from the phone's sensors, so they need no
model. Two things do need one:

  - Motion: is the user moving (walking, stairs) or still (sitting, standing)? From 2.56-second
    windows of accelerometer + gyroscope data (50 Hz), as in standard activity recognition.
    Stage 3 showed walking-level motion blur raises face EER 7x.
  - Noise type: is the background the kind that hurts voice verification? Stage 3 showed that the
    same loudness is harmless in a car but bad in a restaurant (other people talking). From a
    4-second microphone clip, using loudness-independent spectrum and rhythm features, because the
    level itself is measured separately.

Both use small feature-based classifiers (random forests): the data are small (8 users, 17 noise
environments) and the features are cheap enough to compute on a phone.
"""
import numpy as np

IMU_RATE = 50            # Hz
WINDOW = 128             # samples = 2.56 s, the usual activity-recognition window
STEP = 64                # 50% overlap
AUDIO_RATE = 16_000


# ---------------------------------------------------------------- motion

def load_imu(path) -> np.ndarray:
    """(N, 3) samples from a whitespace-separated text file (accelerometer m/s^2 or gyroscope rad/s)."""
    return np.loadtxt(path, dtype=np.float32, ndmin=2)


def windows(n_start: int, n_end: int, window=WINDOW, step=STEP):
    """Start indices of full windows inside [n_start, n_end)."""
    return list(range(n_start, n_end - window + 1, step))


def _signal_features(x: np.ndarray, rate=IMU_RATE):
    """Statistics of one 1-D signal, plus its dominant rhythm (e.g. steps per second)."""
    centred = x - x.mean()
    spectrum = np.abs(np.fft.rfft(centred)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / rate)
    k = int(np.argmax(spectrum[1:])) + 1 if len(spectrum) > 1 else 0
    total = spectrum[1:].sum()
    return [x.mean(), x.std(), x.min(), x.max(), np.percentile(x, 10), np.percentile(x, 90),
            np.abs(np.diff(x)).mean(), freqs[k], spectrum[k] / total if total > 0 else 0.0]


MOTION_FEATURE_NAMES = [f"{sensor}_{part}_{stat}" for sensor in ("acc", "gyro") for part in ("x", "y", "z", "mag")
                        for stat in ("mean", "std", "min", "max", "p10", "p90", "jerk", "freq", "freq_power")]


def motion_features(acc: np.ndarray, gyro: np.ndarray) -> np.ndarray:
    """One window of accelerometer and gyroscope data (each (WINDOW, 3)) -> feature vector."""
    feats = []
    for sig in (acc, gyro):
        for axis in range(3):
            feats += _signal_features(sig[:, axis])
        feats += _signal_features(np.linalg.norm(sig, axis=1))
    return np.array(feats, dtype=np.float32)


def accel_magnitude_std(acc: np.ndarray) -> float:
    """Simple rule-based baseline: how much the total acceleration varies within the window."""
    return float(np.linalg.norm(acc, axis=1).std())


# ---------------------------------------------------------------- noise type

def _frame_power(wav, frame, hop):
    n = 1 + max(0, (len(wav) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = wav[idx] * np.hanning(frame)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2          # (frames, frame // 2 + 1)


def _mel_filterbank(n_mels, n_fft, rate):
    mel = lambda f: 2595 * np.log10(1 + f / 700)               # noqa: E731
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)               # noqa: E731
    edges = inv(np.linspace(mel(50), mel(rate / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * edges / rate).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        lo, mid, hi = bins[m - 1], bins[m], bins[m + 1]
        if mid > lo:
            fb[m - 1, lo:mid] = (np.arange(lo, mid) - lo) / (mid - lo)
        if hi > mid:
            fb[m - 1, mid:hi] = (hi - np.arange(mid, hi)) / (hi - mid)
    return fb


N_MELS = 32
NOISE_FEATURE_NAMES = ([f"mel{i}_mean" for i in range(N_MELS)] + [f"mel{i}_std" for i in range(N_MELS)] +
                       ["flatness", "flux", "speech_rhythm", "level_variation"])


def noise_features(wav: np.ndarray, rate=AUDIO_RATE) -> np.ndarray:
    """
    Loudness-independent description of a background-noise clip:
      - shape of the log-mel spectrum (mean and variation per band, overall level removed)
      - spectral flatness (hiss-like = flat, tonal = peaky) and spectral flux (how fast it changes)
      - speech rhythm: share of the speech-band energy envelope that fluctuates at 2-8 Hz, the
        syllable rate of human speech. Babble (other people talking) scores high.
      - level variation: how much the loudness fluctuates over time
    """
    frame, hop = 512, 160                                      # 32 ms frames, 10 ms hop
    power = _frame_power(wav.astype(np.float64), frame, hop) + 1e-12
    logmel = np.log(power @ _mel_filterbank(N_MELS, frame, rate).T + 1e-12)
    logmel -= logmel.mean()                                    # remove the overall level
    flatness = np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1)
    flux = np.sqrt((np.diff(np.log(power), axis=0) ** 2).mean(axis=1)) if len(power) > 1 else np.zeros(1)
    freqs = np.fft.rfftfreq(frame, 1 / rate)
    band = power[:, (freqs >= 300) & (freqs <= 3400)].sum(axis=1)
    envelope = np.log(band)
    env_spec = np.abs(np.fft.rfft(envelope - envelope.mean())) ** 2
    env_freqs = np.fft.rfftfreq(len(envelope), hop / rate)
    in_speech = env_spec[(env_freqs >= 2) & (env_freqs <= 8)].sum()
    in_all = env_spec[(env_freqs >= 0.5) & (env_freqs <= 20)].sum()
    return np.concatenate([logmel.mean(axis=0), logmel.std(axis=0),
                           [flatness.mean(), flux.mean(), in_speech / in_all if in_all > 0 else 0.0,
                            envelope.std()]]).astype(np.float32)
