"""
Live typing challenge: keystroke verification of people typing in a browser, with the trained model.

People enrol by typing a few sentences; then they log in as themselves, or try to log in as
someone else. Every attempt is scored with the same model and threshold as in the evaluation
(scripts/evaluate_keystroke_enrolment.py, 5 enrolled sentences), and the room's live acceptance
rates are kept, so the audience can watch FAR and FRR being measured on themselves.

Browser events become exactly the features of the Aalto training data (verified on the data):
    keycode  browser keyCode / 255
    hl[i]    release_i - press_i                       (hold time, seconds)
    il[i]    press_i - release_{i-1}                   (gap; for the first key, -hl[0])
    pl[i]    press_i - press_{i-1}                     (0 for the first key)
    rl[i]    release_i - release_{i-1}                 (0 for the first key)
with keys ordered by press time. Models from runs 1-3 were trained with key codes divided by 255 once
more; the checkpoint says which scaling it needs (src/keystroke_data.checkpoint_keycode_divisor).

Privacy: only 128-number embeddings are kept, never the keystrokes; everything is in memory,
profiles expire after PROFILE_TTL seconds, and an enrolled person can delete their profile.
"""
import secrets
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from src.keystroke_data import KeystrokeSet, Standardizer, _to_array, checkpoint_keycode_divisor

MIN_KEYS, MAX_KEYS = 10, 300
MAX_PROFILES = 200
PROFILE_TTL = 12 * 3600
ENROL_SAMPLES = 5
NAME_LEN = 24


class BadSample(ValueError):
    """The submitted keystrokes cannot be used (too short, malformed, implausible timings)."""


def clean_sample(sample) -> np.ndarray:
    """[[keyCode, press_ms, release_ms], ...] -> float array sorted by press time, validated."""
    try:
        arr = np.asarray(sample, dtype=np.float64)
    except (TypeError, ValueError):
        raise BadSample("keystrokes must be a list of [keyCode, press_ms, release_ms]")
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise BadSample("keystrokes must be a list of [keyCode, press_ms, release_ms]")
    if not np.isfinite(arr).all():
        raise BadSample("keystroke times must be numbers")
    if not MIN_KEYS <= len(arr) <= MAX_KEYS:
        raise BadSample(f"type between {MIN_KEYS} and {MAX_KEYS} keys")
    arr = arr[np.argsort(arr[:, 1], kind="stable")]
    arr[:, 2] = np.maximum(arr[:, 2], arr[:, 1])       # clock jitter: a release can never precede its press
    if (arr[:, 2] - arr[:, 1] > 60_000).any():        # real typists sometimes rest on a key for seconds
        raise BadSample("a key was held for more than a minute")
    if arr[-1, 2] - arr[0, 1] > 300_000:
        raise BadSample("a sample can last at most 5 minutes")
    if ((arr[:, 0] < 0) | (arr[:, 0] > 255)).any():
        raise BadSample("key codes must be between 0 and 255")
    return arr


def timing_features(arr: np.ndarray):
    """Cleaned sample -> (keycodes as in the dataset, [hl, il, pl, rl] in seconds)."""
    press, release = arr[:, 1] / 1000.0, arr[:, 2] / 1000.0
    prev_press = np.r_[press[0], press[:-1]]           # the first key's "previous key" is itself
    prev_release = np.r_[release[0], release[:-1]]
    hl = release - press
    il = press - prev_release
    pl = press - prev_press
    rl = release - prev_release
    return arr[:, 0] / 255.0, [hl, il, pl, rl]


def to_keystroke_set(samples, max_len: int, keycode_divisor: float = 1.0) -> KeystrokeSet:
    xs, lengths = [], []
    for s in samples:
        codes, timings = timing_features(s)
        x, n = _to_array(codes, timings, max_len, keycode_divisor)     # same scaling as training
        xs.append(x)
        lengths.append(n)
    ids = np.array([str(i) for i in range(len(xs))])
    return KeystrokeSet(np.stack(xs).astype(np.float32), np.array(lengths), ids, ids,
                        {s: i for i, s in enumerate(ids)})


class Embedder:
    """Wraps the trained TypeNet checkpoint: cleaned samples -> unit-length embeddings."""

    def __init__(self, checkpoint_path, device="cpu"):
        import torch
        from src.verifiers.keystroke import build_model
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.model = build_model(**ckpt["config"]).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.scaler = Standardizer.from_dict(ckpt["standardizer"])
        self.max_len, self.device = ckpt["max_len"], device
        self.keycode_divisor = checkpoint_keycode_divisor(ckpt)
        self.lock = threading.Lock()

    def __call__(self, samples) -> np.ndarray:
        from src.verifiers.keystroke import embed
        data = self.scaler.transform(to_keystroke_set(samples, self.max_len, self.keycode_divisor))
        with self.lock:
            return embed(self.model, data, self.device)


@dataclass
class Profile:
    id: str
    name: str
    token: str
    embeddings: np.ndarray
    created: float = field(default_factory=time.time)
    self_similarity: float = 0.0


class TypingRoom:
    """All profiles and attempts of one live session (in memory)."""

    def __init__(self, embed, threshold: float, clock=time.time):
        self.embed, self.threshold, self.clock = embed, threshold, clock
        self.profiles: dict[str, Profile] = {}
        self.attempts: list[dict] = []
        self.lock = threading.Lock()

    # ---------------------------------------------------------------- helpers
    def _expire(self):
        now = self.clock()
        for pid in [p.id for p in self.profiles.values() if now - p.created > PROFILE_TTL]:
            del self.profiles[pid]

    def _profile(self, pid) -> Profile:
        self._expire()
        if pid not in self.profiles:
            raise KeyError("this profile does not exist (it may have expired or been deleted)")
        return self.profiles[pid]

    @staticmethod
    def _name(name) -> str:
        name = " ".join(str(name or "").split())[:NAME_LEN]
        if not name:
            raise BadSample("enter a name")
        return name

    def score(self, pid, sample) -> float:
        """Mean cosine similarity between one typed sample and the profile's enrolled samples."""
        p = self._profile(pid)
        e = self.embed([clean_sample(sample)])[0]
        return float((p.embeddings @ e).mean())

    # ---------------------------------------------------------------- actions
    def enrol(self, name, samples) -> dict:
        name = self._name(name)
        if not isinstance(samples, list) or len(samples) != ENROL_SAMPLES:
            raise BadSample(f"enrol with exactly {ENROL_SAMPLES} typed sentences")
        emb = self.embed([clean_sample(s) for s in samples])
        sims = emb @ emb.T
        self_sim = float(sims[~np.eye(len(emb), dtype=bool)].mean())
        with self.lock:
            self._expire()
            if len(self.profiles) >= MAX_PROFILES:
                raise BadSample("the room is full; ask the presenter to reset it")
            p = Profile(secrets.token_hex(6), name, secrets.token_urlsafe(16), emb, self.clock(), self_sim)
            self.profiles[p.id] = p
        return {"id": p.id, "name": p.name, "token": p.token, "self_similarity": self_sim}

    def verify(self, pid, sample, attacker=None, live=False) -> dict:
        """
        Score a login attempt on profile `pid`. `attacker` is the name typed by the person trying;
        None means the profile owner is logging in. `live=True` only scores (while typing) and records nothing.
        """
        s = self.score(pid, sample)
        accepted = s >= self.threshold
        result = {"score": s, "threshold": self.threshold, "accepted": bool(accepted)}
        if live:
            return result
        with self.lock:
            target = self._profile(pid)
            impostor = attacker is not None
            self.attempts.append({"time": self.clock(), "target": target.name, "target_id": pid,
                                  "attacker": self._name(attacker) if impostor else target.name,
                                  "impostor": impostor, "score": s, "accepted": bool(accepted)})
        return result

    def delete(self, pid, token) -> None:
        with self.lock:
            p = self._profile(pid)
            if not secrets.compare_digest(p.token, str(token or "")):
                raise PermissionError("wrong token for this profile")
            del self.profiles[pid]

    def reset(self) -> None:
        with self.lock:
            self.profiles.clear()
            self.attempts.clear()

    def status(self) -> dict:
        with self.lock:
            self._expire()
            gen = [a for a in self.attempts if not a["impostor"]]
            imp = [a for a in self.attempts if a["impostor"]]
            fooled = sorted((a for a in imp if a["accepted"]), key=lambda a: -a["score"])
            closest = sorted((a for a in imp if not a["accepted"]), key=lambda a: -a["score"])
            row = lambda a: {k: (round(a[k], 3) if k == "score" else a[k])  # noqa: E731
                             for k in ("attacker", "target", "score", "accepted")}
            return {
                "threshold": self.threshold,
                "profiles": [{"id": p.id, "name": p.name} for p in sorted(self.profiles.values(), key=lambda p: p.created)],
                "genuine": {"attempts": len(gen), "accepted": sum(a["accepted"] for a in gen)},
                "impostor": {"attempts": len(imp), "accepted": sum(a["accepted"] for a in imp)},
                "fooled": [row(a) for a in fooled[:10]],
                "closest": [row(a) for a in closest[:5]],
                "recent": [row(a) for a in self.attempts[-8:][::-1]],
            }
