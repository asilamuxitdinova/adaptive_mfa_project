"""
Stage 6: the adaptive factor selector, run on real (measured) numbers.

Same selection logic as the Step 1 demo (adaptive_mfa_demo.py), following the paper:
  objective 1  high trust with few factors          (trust - SIZE_PENALTY x number of factors)
  objective 2  do not repeat the previous selection (penalty for overlap; exact repeat not allowed)
  a set must reach REQUIRED_TRUST (capped at U_MAX); among near-best sets one is picked at random

Five strategies are compared:
  paper_adaptive    the paper's method: Table II trust + its hard rules (100-1000 lux, <= 60 dB, still)
  learned_adaptive  our method: the Stage 5 learned trust, which follows the measured error rates
  learned_guarded   the same, but a factor is only used if its predicted EER is at most MAX_EER (5%):
                    the data-driven version of the paper's hard usability rules
  optimal           static: highest Table II trust, ignores the situation and the history
  random            two available factors at random

Factors: face, voice and keystroke (measured in Stages 2-4) and fingerprint (no public data, so
the paper's EER of 2% is used for it everywhere).
"""
from itertools import combinations

from src.trust import TrustModel

FACTORS = ["Face", "Voice", "Keystroke", "Fingerprint"]
NEEDS_HARDWARE = {"Face": "camera", "Voice": "microphone", "Keystroke": "keyboard", "Fingerprint": "fingerprint reader"}
HARDWARE = {   # same assumption as the demo
    "FD": {"camera", "microphone", "keyboard", "fingerprint reader"},
    "PD": {"camera", "microphone", "keyboard", "fingerprint reader"},
    "HD": {"camera", "microphone", "keyboard", "fingerprint reader"},
}
SIZE_PENALTY = 0.15
REPEAT_PENALTY = 1.0
NEAR_BEST = 0.10
MAX_SIZE = 3
MAX_EER = 0.05      # usability guard, fixed before evaluation: about the paper's own face (lip) EER


def available(device):
    return [f for f in FACTORS if NEEDS_HARDWARE[f] in HARDWARE[device]]


class Selector:
    def __init__(self, tm: TrustModel):
        self.tm = tm
        self.required = tm.m.get("required_trust", 2.5)
        self.u_max = tm.m.get("u_max", 3.97)

    def factor_trust(self, factor, ctx, kind):
        if kind == "paper":
            return self.tm.paper_trust(factor, ctx)
        return self.tm.trust(factor, ctx)

    def set_trust(self, factors, ctx, kind):
        return min(self.u_max, sum(self.factor_trust(f, ctx, kind) for f in factors))

    def predicted_eer(self, factor, ctx):
        e = self.tm.eer(factor, ctx)
        return self.tm.m["paper_eer"].get(factor, 0.0) if e is None else e

    def _candidates(self, ctx, kind, use_environment, max_eer=None):
        usable = [f for f in available(ctx["device"])
                  if (not use_environment or self.factor_trust(f, ctx, kind) > 0)
                  and (max_eer is None or self.predicted_eer(f, ctx) <= max_eer)]
        for k in range(1, MAX_SIZE + 1):
            yield from combinations(usable, k)

    def adaptive(self, ctx, previous, rng, kind, max_eer=None):
        """Returns (factors, reached_required_trust). `max_eer` drops factors predicted to be worse than that."""
        scored, fallback = [], []
        for s in self._candidates(ctx, kind, use_environment=True, max_eer=max_eer):
            t = self.set_trust(s, ctx, kind)
            fallback.append((t, s))
            if t < self.required or (previous and set(s) == set(previous)):
                continue
            overlap = len(set(s) & set(previous)) / len(set(s) | set(previous)) if previous else 0.0
            scored.append((t - SIZE_PENALTY * len(s) - REPEAT_PENALTY * overlap, s))
        if not scored:                     # nothing reaches the required trust: use the strongest set there is
            return (max(fallback)[1] if fallback else ()), False
        best = max(score for score, _ in scored)
        return rng.choice([s for score, s in scored if score >= best - NEAR_BEST]), True

    def can_reach(self, ctx, kind, max_eer=None):
        """Whether any set (repeats allowed) reaches the required trust here."""
        return any(self.set_trust(s, ctx, kind) >= self.required
                   for s in self._candidates(ctx, kind, use_environment=True, max_eer=max_eer))

    def optimal(self, ctx):
        """Static: best Table II set for this device and network, ignoring the situation and history."""
        base = {k: ctx[k] for k in ("device", "medium")}
        quiet = {**base, "lux": 300, "noise_db": 35, "moving": False}          # Table II values, no rules applied
        sets = [s for s in self._candidates(quiet, "paper", False) if self.set_trust(s, quiet, "paper") >= self.required]
        return max(sets, key=lambda s: (self.set_trust(s, quiet, "paper") - SIZE_PENALTY * len(s), s))

    @staticmethod
    def random(ctx, rng):
        return tuple(rng.sample(available(ctx["device"]), 2))
