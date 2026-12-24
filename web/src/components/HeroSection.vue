<script setup>
import { computed, inject, onBeforeUnmount, ref, watch } from "vue";
import FactorIcon from "./FactorIcon.vue";
import { FACTOR } from "../api.js";

const results = inject("results");
const s = computed(() => results.value?.selector.summary);

// Count-up animation for the headline numbers.
const shown = ref({ genuine: 0, ratio: 0, paperNoSet: 0, oursNoSet: 0 });
let raf = 0;
watch(s, (sum) => {
  if (!sum) return;
  const target = {
    genuine: 100 * sum.learned_guarded.genuine_pass,
    ratio: sum.paper_adaptive.impostor_accept / sum.learned_guarded.impostor_accept,
    paperNoSet: 100 * sum.paper_adaptive.no_set_rate,
    oursNoSet: 100 * sum.learned_guarded.no_set_rate,
  };
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / 1400), e = 1 - Math.pow(1 - k, 3);
    shown.value = Object.fromEntries(Object.entries(target).map(([key, v]) => [key, v * e]));
    if (k < 1) raf = requestAnimationFrame(step);
  };
  raf = requestAnimationFrame(step);
}, { immediate: true });
onBeforeUnmount(() => cancelAnimationFrame(raf));

const orbits = [
  { f: "Face", r: 118, dur: 14, delay: 0 },
  { f: "Voice", r: 118, dur: 14, delay: -7 },
  { f: "Keystroke", r: 172, dur: 22, delay: -3 },
  { f: "Fingerprint", r: 172, dur: 22, delay: -14 },
];
</script>

<template>
  <section class="hero">
    <div class="glow g1" aria-hidden="true"></div>
    <div class="glow g2" aria-hidden="true"></div>
    <div class="wrap grid">
      <div class="copy">
        <span class="eyebrow">Adaptive multi-factor authentication</span>
        <h1>Ask for the login checks that <span class="hl">actually work</span> right&nbsp;here, right&nbsp;now.</h1>
        <p class="lead">Your face fails in the dark. Your voice fails in a loud restaurant. We measured how much each check really fails in each situation, and let those numbers decide what to ask for.</p>
        <div class="cta">
          <a class="btn" href="#arena">Try to fool our AI</a>
          <a class="btn ghost" href="#lab">Open the situation lab</a>
        </div>
      </div>

      <div class="orbit" aria-hidden="true">
        <div v-for="o in orbits" :key="o.f + 'ring'" class="ring" :style="{ width: 2 * o.r + 'px', height: 2 * o.r + 'px' }"></div>
        <div class="core">
          <svg width="54" height="54" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">
            <rect x="5" y="10.5" width="14" height="10" rx="2.5" /><path d="M8 10.5V8a4 4 0 0 1 8 0v2.5" /><circle cx="12" cy="15.5" r="1.4" fill="currentColor" />
          </svg>
        </div>
        <div v-for="o in orbits" :key="o.f" class="sat"
             :style="{ '--r': o.r + 'px', animationDuration: o.dur + 's', animationDelay: o.delay + 's' }">
          <span class="orb" :style="{ background: FACTOR[o.f].color, animationDuration: o.dur + 's', animationDelay: o.delay + 's' }">
            <FactorIcon :name="FACTOR[o.f].icon" :size="24" />
          </span>
        </div>
      </div>
    </div>

    <div class="wrap stats">
      <div class="stat">
        <span class="big num">{{ shown.genuine.toFixed(1) }}%</span>
        <p>of real users get in, close to the {{ s ? (100 * s.paper_adaptive.genuine_pass).toFixed(1) : '…' }}% of the paper's method</p>
      </div>
      <div class="stat accent">
        <span class="big num">{{ shown.ratio.toFixed(1) }}×</span>
        <p>fewer impostors get in, using the error rates we measured</p>
      </div>
      <div class="stat">
        <span class="big num">{{ shown.paperNoSet.toFixed(1) }}% → {{ shown.oursNoSet.toFixed(1) }}%</span>
        <p>of logins where no set of checks is strong enough (paper → ours)</p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.hero { overflow: hidden; padding-block: clamp(48px, 8vw, 96px) 64px; }
.glow { position: absolute; border-radius: 50%; filter: blur(90px); opacity: .45; pointer-events: none; }
.g1 { width: 520px; height: 520px; background: var(--typing); top: -180px; right: -120px; }
.g2 { width: 420px; height: 420px; background: var(--face); bottom: -220px; left: -160px; opacity: .3; }
.grid { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); gap: 40px; align-items: center; position: relative; }
@media (max-width: 900px) { .grid { grid-template-columns: 1fr; } .orbit { order: -1; } }
h1 { font-size: clamp(2.5rem, 6.4vw, 5rem); font-weight: 800; margin-top: 16px; }
.hl { background: linear-gradient(100deg, var(--ours), var(--finger) 40%, var(--typing) 70%, var(--paper)); -webkit-background-clip: text; background-clip: text; color: transparent; }
.lead { font-size: clamp(1.05rem, 1.6vw, 1.25rem); color: var(--muted); margin-top: 22px; max-width: 34em; }
.cta { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 30px; }

.orbit { position: relative; height: 400px; display: grid; place-items: center; }
@media (max-width: 520px) { .orbit { height: 330px; transform: scale(.8); } }
.ring { position: absolute; border-radius: 50%; border: 1px dashed var(--line); }
.core { width: 104px; height: 104px; border-radius: 30px; display: grid; place-items: center; background: linear-gradient(145deg, var(--card-2), var(--bg-2)); border: 1px solid var(--line); color: var(--ink); box-shadow: 0 0 60px -10px var(--ours); z-index: 2; }
.sat { position: absolute; width: 0; height: 0; animation: spin linear infinite; }
.orb { position: absolute; left: var(--r); width: 52px; height: 52px; margin: -26px; border-radius: 16px; display: grid; place-items: center; color: #140f2b; box-shadow: 0 10px 30px -8px currentColor; animation: spin linear infinite reverse; }
@keyframes spin { to { transform: rotate(360deg); } }

.stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-top: 56px; position: relative; }
@media (max-width: 760px) { .stats { grid-template-columns: 1fr; } }
.stat { border: 1px solid var(--line); border-radius: var(--r); padding: 20px 22px; background: color-mix(in srgb, var(--card) 70%, transparent); display: grid; gap: 6px; }
.stat .big { font-size: clamp(1.7rem, 3.2vw, 2.4rem); font-weight: 600; }
.stat p { color: var(--muted); font-size: 0.92rem; }
.stat.accent { border-color: color-mix(in srgb, var(--ours) 55%, transparent); background: color-mix(in srgb, var(--ours) 9%, var(--card)); }
.stat.accent .big { color: var(--ours); }
</style>
