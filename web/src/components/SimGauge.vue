<script setup>
import { computed } from "vue";

// Semicircle gauge: how similar this typing is to the enrolled profile, against the threshold.
const props = defineProps({
  score: { type: Number, default: null },
  threshold: { type: Number, default: 0.46 },
});
const LO = -0.2, HI = 1;
const angle = (v) => Math.PI * (1 - (Math.min(HI, Math.max(LO, v)) - LO) / (HI - LO)); // left = low
const pt = (v, r) => [100 + r * Math.cos(angle(v)), 100 - r * Math.sin(angle(v))];
// needle drawn pointing left (lowest value) and rotated, so CSS can animate the swing
const needleDeg = computed(() => 180 * ((Math.min(HI, Math.max(LO, props.score ?? LO)) - LO) / (HI - LO)));
const tick = computed(() => [pt(props.threshold, 62), pt(props.threshold, 94)]);
const arc = (from, to, r) => {
  const [x1, y1] = pt(from, r), [x2, y2] = pt(to, r);
  return `M ${x1} ${y1} A ${r} ${r} 0 0 1 ${x2} ${y2}`;
};
const pass = computed(() => props.score !== null && props.score >= props.threshold);
</script>

<template>
  <div class="gauge" role="img" :aria-label="score === null ? 'No score yet' : `Similarity ${score.toFixed(2)}, needed ${threshold.toFixed(2)}`">
    <svg viewBox="0 0 200 118">
      <defs>
        <linearGradient id="gauge-grad" x1="0" x2="1">
          <stop offset="0" stop-color="var(--bad)" /><stop offset=".5" stop-color="var(--voice)" /><stop offset="1" stop-color="var(--ours)" />
        </linearGradient>
      </defs>
      <path :d="arc(LO, HI, 80)" stroke="var(--card-2)" stroke-width="18" fill="none" stroke-linecap="round" />
      <path :d="arc(LO, HI, 80)" stroke="url(#gauge-grad)" stroke-width="10" fill="none" stroke-linecap="round" opacity=".9" />
      <line :x1="tick[0][0]" :y1="tick[0][1]" :x2="tick[1][0]" :y2="tick[1][1]" stroke="var(--ink)" stroke-width="3" stroke-linecap="round" />
      <g class="needle" :style="{ transform: `rotate(${needleDeg}deg)` }">
        <line x1="100" y1="100" x2="30" y2="100" :stroke="pass ? 'var(--ours)' : 'var(--ink)'" stroke-width="4" stroke-linecap="round" />
      </g>
      <circle cx="100" cy="100" r="7" :fill="pass ? 'var(--ours)' : 'var(--ink)'" />
    </svg>
    <div class="read">
      <span class="num big" :class="{ pass }">{{ score === null ? "–" : score.toFixed(2) }}</span>
      <span class="hint">similarity · needed {{ threshold.toFixed(2) }}</span>
    </div>
  </div>
</template>

<style scoped>
.gauge { display: grid; justify-items: center; gap: 2px; }
svg { width: 100%; max-width: 260px; overflow: visible; }
.needle { transform-origin: 100px 100px; transition: transform .45s cubic-bezier(.3, 1.4, .5, 1); }
.read { display: grid; justify-items: center; margin-top: -10px; }
.big { font-size: 1.9rem; font-weight: 600; }
.big.pass { color: var(--ours); }
</style>
