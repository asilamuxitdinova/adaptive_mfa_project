<script setup>
import { computed } from "vue";

// A live "piano roll" of the keys being typed: each bar is one key, from press to release.
// Colour follows how long the key was held, so every typist paints a different pattern.
const props = defineProps({ keys: { type: Array, default: () => [] } });
const W = 640, H = 96, WINDOW = 5000; // ms shown

const bars = computed(() => {
  const ks = props.keys;
  if (!ks.length) return [];
  const end = Math.max(...ks.map((k) => k[2]));
  const start = end - WINDOW;
  return ks.filter((k) => k[2] >= start).map((k, i) => {
    const hold = k[2] - k[1];
    const hue = 160 - Math.min(1, hold / 220) * 200; // short holds mint, long holds pink
    const lane = k[0] === 32 ? 2 : k[0] === 16 || k[0] === 8 ? 0 : 1;
    return {
      x: Math.max(0, ((k[1] - start) / WINDOW) * W), w: Math.max(4, (hold / WINDOW) * W),
      y: 10 + lane * 28, color: `hsl(${(hue + 360) % 360} 90% 65%)`, key: `${k[1]}-${i}`,
    };
  });
});
</script>

<template>
  <figure class="rhythm" aria-label="Your typing rhythm: each bar is one key, its length is how long you held it">
    <svg :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none">
      <line v-for="y in [24, 52, 80]" :key="y" x1="0" :x2="W" :y1="y" :y2="y" class="lane" />
      <rect v-for="b in bars" :key="b.key" :x="b.x" :y="b.y" :width="b.w" height="20" rx="6" :fill="b.color" class="bar" />
    </svg>
    <figcaption><span>your rhythm, last 5 seconds</span><span class="legend"><i class="s"></i>short hold<i class="l"></i>long hold</span></figcaption>
  </figure>
</template>

<style scoped>
.rhythm { margin: 0; display: grid; gap: 6px; }
svg { width: 100%; height: 96px; background: var(--bg); border-radius: 12px; border: 1px solid var(--line); }
.lane { stroke: var(--line); stroke-dasharray: 2 6; }
.bar { animation: pop .18s ease-out; }
@keyframes pop { from { opacity: 0; } to { opacity: 1; } }
figcaption { display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; font: 500 0.75rem/1 var(--mono); color: var(--muted); }
.legend { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 14px; height: 8px; border-radius: 3px; display: inline-block; margin-left: 6px; }
.legend .s { background: hsl(160 90% 65%); } .legend .l { background: hsl(320 90% 65%); }
</style>
