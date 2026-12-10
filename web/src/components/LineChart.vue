<script setup>
import { computed } from "vue";

// Small SVG line chart with one scale for marks, ticks and labels. Lines draw themselves in.
const props = defineProps({
  series: { type: Array, required: true }, // [{ points: [[x, y]], color, dashed?, dots?, label? }]
  xdom: { type: Array, required: true }, ydom: { type: Array, required: true },
  xticks: { type: Array, required: true }, yticks: { type: Array, required: true },
  xlog: Boolean, band: Array, bandLabel: String,
  xlabel: String, ylabel: String, yfmt: { type: Function, default: (v) => v }, xfmt: { type: Function, default: (v) => v },
  title: String,
});
const W = 540, H = 280, m = { l: 52, r: 18, t: 16, b: 46 };
const iw = W - m.l - m.r, ih = H - m.t - m.b;
const fx = (x) => (props.xlog ? Math.log10(x) : x);
const X = (x) => m.l + ((fx(x) - fx(props.xdom[0])) / (fx(props.xdom[1]) - fx(props.xdom[0]))) * iw;
const Y = (y) => m.t + ih - ((Math.min(props.ydom[1], Math.max(props.ydom[0], y)) - props.ydom[0]) / (props.ydom[1] - props.ydom[0])) * ih;
const paths = computed(() => props.series.map((s) => ({
  ...s, d: s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(""),
})));
</script>

<template>
  <svg :viewBox="`0 0 ${W} ${H}`" class="chart" role="img" :aria-label="title">
    <rect v-if="band" :x="X(band[0])" :y="m.t" :width="X(band[1]) - X(band[0])" :height="ih" class="band" />
    <text v-if="band && bandLabel" :x="(X(band[0]) + X(band[1])) / 2" :y="m.t + 14" text-anchor="middle" class="bandlbl">{{ bandLabel }}</text>
    <line v-for="t in yticks" :key="'y' + t" :x1="m.l" :x2="W - m.r" :y1="Y(t)" :y2="Y(t)" class="grid" />
    <text v-for="t in yticks" :key="'yl' + t" :x="m.l - 8" :y="Y(t) + 4" text-anchor="end">{{ yfmt(t) }}</text>
    <text v-for="t in xticks" :key="'xl' + t" :x="X(t)" :y="H - m.b + 18" text-anchor="middle">{{ xfmt(t) }}</text>
    <text :x="m.l + iw / 2" :y="H - 6" text-anchor="middle" class="axis">{{ xlabel }}</text>
    <text :x="14" :y="m.t + ih / 2" text-anchor="middle" :transform="`rotate(-90 14 ${m.t + ih / 2})`" class="axis">{{ ylabel }}</text>
    <g v-for="(s, i) in paths" :key="i">
      <path :d="s.d" fill="none" :stroke="s.color" :stroke-width="s.width || 3" :stroke-dasharray="s.dashed ? '7 6' : null"
            stroke-linecap="round" stroke-linejoin="round" pathLength="1" :class="{ draw: !s.dashed }" />
      <template v-if="s.dots"><circle v-for="(p, j) in s.points" :key="j" :cx="X(p[0])" :cy="Y(p[1])" r="4.5" :fill="s.color" class="dot" /></template>
      <text v-if="s.label" :x="X(s.points[s.labelAt ?? s.points.length - 1][0]) + (s.dx ?? 8)" :y="Y(s.points[s.labelAt ?? s.points.length - 1][1]) + (s.dy ?? -8)"
            :text-anchor="s.anchor || 'start'" :fill="s.color" class="lbl">{{ s.label }}</text>
    </g>
  </svg>
</template>

<style scoped>
.chart { width: 100%; max-width: 680px; height: auto; display: block; overflow: visible; margin-inline: auto; }
text { fill: var(--muted); font: 500 11px var(--mono); }
.axis { fill: var(--dim); }
.lbl { font: 700 12px var(--body); }
.grid { stroke: var(--line); stroke-dasharray: 2 5; }
.band { fill: color-mix(in srgb, var(--paper) 14%, transparent); }
.bandlbl { fill: var(--paper); font-weight: 600; }
.draw { stroke-dasharray: 1; stroke-dashoffset: 1; animation: draw 1.2s cubic-bezier(.4, 0, .2, 1) forwards; }
@keyframes draw { to { stroke-dashoffset: 0; } }
.dot { animation: rise .5s both; }
</style>
