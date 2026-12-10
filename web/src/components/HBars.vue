<script setup>
// Horizontal bars that grow in; one row per strategy.
defineProps({
  rows: { type: Array, required: true }, // [{ label, value, color, strong? }]
  min: { type: Number, default: 0 }, max: { type: Number, required: true },
  fmt: { type: Function, default: (v) => v }, title: String,
});
</script>

<template>
  <div class="hbars" role="img" :aria-label="title">
    <div v-for="(r, i) in rows" :key="r.label" class="row" :class="{ strong: r.strong }">
      <span class="name">{{ r.label }}</span>
      <span class="track">
        <i :style="{ width: `${Math.max(1.5, (100 * (r.value - min)) / (max - min))}%`, background: r.color, animationDelay: `${i * 0.08}s` }"></i>
      </span>
      <span class="val num">{{ fmt(r.value) }}</span>
    </div>
  </div>
</template>

<style scoped>
.hbars { display: grid; gap: 10px; }
.row { display: grid; grid-template-columns: 130px minmax(0, 1fr) 76px; gap: 12px; align-items: center; font-size: .92rem; }
.row.strong .name { color: var(--ours); font-weight: 700; }
.track { height: 22px; border-radius: 8px; background: var(--card-2); overflow: hidden; }
.track i { display: block; height: 100%; border-radius: 8px; transform-origin: left; animation: grow .9s cubic-bezier(.2, .8, .2, 1) both; }
@keyframes grow { from { transform: scaleX(0); } }
.val { text-align: right; font-weight: 600; }
@media (max-width: 480px) { .row { grid-template-columns: 92px minmax(0, 1fr) 64px; font-size: .82rem; } }
</style>
