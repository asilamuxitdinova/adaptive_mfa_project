"""
Stage 5: the learned trust function.

The paper scores a factor in a device + network context as

    trust = preference(device, medium) x (1 - EER)

where the preferences come from its pairwise-comparison model (NLPPPC) and the EER is one fixed
value per factor taken from the literature (Table I). Stage 2-4 measured real EERs that change
with the situation, so here:

    learned trust = preference(device, medium) x (1 - 2 x EER_measured(context))

  - preference(device, medium): the paper's Table II values with its literature EER scaling undone
    (we have no data about devices or networks, so this part stays the paper's)
  - EER_measured(context):
      face      from light (lux) and motion           (Stage 3 curves)
      voice     from noise level (dB) and babble      (Stage 3 + Stage 4, fitted model)
      keystroke from how many sentences were enrolled (Stage 2 enrolment curve)

Why 1 - 2 x EER instead of the paper's 1 - EER: it is Youden's index (sensitivity + specificity - 1)
at the EER operating point. It is 1 for a perfect verifier and 0 for one that is no better than a
coin flip (EER 50%). With the paper's 1 - EER, a coin-flip verifier would keep half of its trust;
Stage 3 found exactly such cases (face at 1 lux: EER 48%). The paper's scaling is still available
(scaling="paper") for comparison.

Everything is stored in results/trust_model.json (written by scripts/fit_trust.py), so the same
numbers can be used by Stage 6 and by the website. This module only needs numpy.
"""
import json
from pathlib import Path

import numpy as np

DEVICES = ["FD", "PD", "HD"]          # fixed (desktop), portable (laptop), handheld (phone)
MEDIA = ["WI", "WL", "CL"]            # wired, wireless, cellular
SPEECH_DB = 65.0                      # Stage 3 assumption: speech reaches the phone at 65 dB


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def voice_features(noise_db, babble, water_wind=0.0, variant="level_babble"):
    """Design row for the voice EER model; noise level is centred on the speech level (65 dB)."""
    d = (np.asarray(noise_db, dtype=float) - SPEECH_DB) / 10.0           # 10-dB steps above speech level
    b, w = np.asarray(babble, dtype=float), np.asarray(water_wind, dtype=float)
    one = np.ones_like(d * b)
    cols = {"level": [one, d * one],
            "level_babble": [one, d * one, b * one, b * d],
            "level_babble_water": [one, d * one, b * one, b * d, w * one, w * d]}[variant]
    return np.stack(cols, axis=-1)


def voice_eer_model(params, clean_eer, noise_db, babble, water_wind=0.0, variant="level_babble"):
    """EER = clean + (0.5 - clean) * sigmoid(linear score): starts at the clean EER, can rise to chance."""
    z = voice_features(noise_db, babble, water_wind, variant) @ np.asarray(params, dtype=float)
    return clean_eer + (0.5 - clean_eer) * sigmoid(z)


class TrustModel:
    def __init__(self, model: dict):
        self.m = model

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    # -------------------------------------------------------- measured EER per factor
    def face_eer(self, lux=300.0, moving=False, blur_px=None):
        f = self.m["face"]
        light_x, light_y = np.log10(f["lux"]), np.asarray(f["light_eer"])
        order = np.argsort(light_x)
        e_light = float(np.interp(np.log10(max(lux, 1e-3)), light_x[order], light_y[order]))   # flat beyond ends
        blur = f["walking_blur_px"] if (moving and blur_px is None) else (blur_px or 0)
        e_blur = float(np.interp(blur, f["blur_px"], f["blur_eer"]))
        clean = f["clean_eer"]
        return min(0.5, clean + max(0.0, e_light - clean) + max(0.0, e_blur - clean))   # excess errors add up

    def voice_eer(self, noise_db=35.0, babble=0.03, water_wind=0.0):
        v = self.m["voice"]
        return float(voice_eer_model(v["params"], v["clean_eer"], noise_db, babble, water_wind, v["variant"]))

    def keystroke_eer(self, enrolled=5):
        k = self.m["keystroke"]
        return float(np.interp(enrolled, k["enrolled"], k["eer"]))

    def eer(self, factor, ctx):
        if factor == "Face":
            return self.face_eer(ctx.get("lux", 300.0), ctx.get("moving", False))
        if factor == "Voice":
            return self.voice_eer(ctx.get("noise_db", 35.0), ctx.get("babble", 0.03), ctx.get("water_wind", 0.0))
        if factor == "Keystroke":
            return self.keystroke_eer(ctx.get("enrolled", 5))
        return None                                          # not measured: keep the paper's value

    # -------------------------------------------------------- trust
    def preference(self, factor, device, medium):
        """Paper's device/medium preference without its literature EER scaling (mean of the two, as in the demo)."""
        p = self.m["preferences"][factor]
        return (p[DEVICES.index(device)] + p[3 + MEDIA.index(medium)]) / 2

    @staticmethod
    def accuracy_weight(eer, scaling="youden"):
        """How much a verifier with this EER counts: 1 - 2 EER (Youden, default) or 1 - EER (paper)."""
        return max(0.0, 1.0 - 2.0 * eer) if scaling == "youden" else 1.0 - eer

    def trust(self, factor, ctx, scaling=None):
        """Learned trust of one factor in a context dict (device, medium, lux, moving, noise_db, babble, enrolled)."""
        pref = self.preference(factor, ctx["device"], ctx["medium"])
        e = self.eer(factor, ctx)
        if e is None:
            e = self.m["paper_eer"].get(factor, 0.0)
        return pref * self.accuracy_weight(e, scaling or self.m.get("scaling", "youden"))

    def paper_trust(self, factor, ctx):
        """The paper's (demo's) trust: Table II value, or 0 if its hard rules exclude the factor here."""
        t = self.m["paper_table_ii"][factor]
        value = (t[DEVICES.index(ctx["device"])] + t[3 + MEDIA.index(ctx["medium"])]) / 2
        rules = self.m["paper_rules"]
        if factor in rules["needs_light"] and not rules["lux_range"][0] <= ctx.get("lux", 300) <= rules["lux_range"][1]:
            return 0.0
        if factor in rules["needs_quiet"] and ctx.get("noise_db", 35) > rules["max_noise_db"]:
            return 0.0
        if factor in rules["needs_still"] and ctx.get("moving", False):
            return 0.0
        return value
