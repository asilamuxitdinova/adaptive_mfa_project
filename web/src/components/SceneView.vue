<script setup>
import { computed } from "vue";
import FactorIcon from "./FactorIcon.vue";

// An illustrated picture of the situation: light, noise, other voices, walking, device.
const props = defineProps({
  lux: Number, noiseDb: Number, babble: Number, moving: Boolean, device: String, place: String,
});
// 0 (pitch dark, 1 lux) ... 1 (bright, 1000+ lux), on a log scale like the eye
const light = computed(() => Math.min(1, Math.max(0, Math.log10(Math.max(1, props.lux)) / 3)));
const waves = computed(() => Math.max(0, Math.round((props.noiseDb - 35) / 8)));
const talk = computed(() => props.babble >= 0.15);
const sky = computed(() => {
  const l = light.value;
  return l > 0.66 ? ["#7ad3ff", "#c9f0ff"] : l > 0.33 ? ["#ff9a6b", "#ffd27a"] : ["#120d34", "#2a1d5c"];
});
</script>

<template>
  <figure class="scene" :aria-label="`${place}: ${Math.round(lux)} lux, ${Math.round(noiseDb)} dB${moving ? ', walking' : ''}`">
    <svg viewBox="0 0 520 300" role="img">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" :stop-color="sky[0]" /><stop offset="1" :stop-color="sky[1]" />
        </linearGradient>
        <radialGradient id="lamp" cx=".5" cy=".5" r=".5">
          <stop offset="0" stop-color="#ffe7a3" stop-opacity=".9" /><stop offset="1" stop-color="#ffe7a3" stop-opacity="0" />
        </radialGradient>
      </defs>
      <!-- room -->
      <rect width="520" height="300" fill="#2b2456" />
      <rect y="232" width="520" height="68" fill="#3a2f72" />
      <rect x="36" y="40" width="150" height="120" rx="10" fill="url(#sky)" stroke="#53468f" stroke-width="6" />
      <line x1="111" y1="40" x2="111" y2="160" stroke="#53468f" stroke-width="5" />
      <circle v-if="light > 0.66" cx="150" cy="78" r="16" fill="#fff4b0" />
      <g v-else-if="light <= 0.33" fill="#fff"><circle cx="70" cy="70" r="1.6" /><circle cx="150" cy="95" r="1.4" /><circle cx="128" cy="60" r="1.2" /><path d="M156 62a12 12 0 1 0 9 20 10 10 0 1 1-9-20z" fill="#e8e4ff" /></g>
      <!-- lamp -->
      <line x1="270" y1="0" x2="270" y2="46" stroke="#53468f" stroke-width="3" />
      <path d="M252 46h36l-8 18h-20z" fill="#ffd23f" />
      <circle cx="270" cy="90" r="90" fill="url(#lamp)" :opacity="light * 0.9" />
      <!-- other people talking -->
      <g v-if="talk" class="talk">
        <g transform="translate(410 120)"><circle r="14" fill="#7b6cc4" /><rect x="-16" y="14" width="32" height="44" rx="14" fill="#7b6cc4" /></g>
        <g transform="translate(462 132)"><circle r="12" fill="#6a5bb3" /><rect x="-14" y="12" width="28" height="40" rx="12" fill="#6a5bb3" /></g>
        <g class="bubble"><rect x="380" y="70" width="46" height="26" rx="10" fill="#fff" /><text x="403" y="88" text-anchor="middle">blah</text></g>
        <g class="bubble b2"><rect x="440" y="88" width="46" height="26" rx="10" fill="#fff" /><text x="463" y="106" text-anchor="middle">haha</text></g>
      </g>
      <!-- noise waves -->
      <g class="waves" transform="translate(372 196)">
        <circle v-for="i in waves" :key="i" :r="10 + i * 12" fill="none" stroke="#ffd23f" stroke-width="3"
                :style="{ animationDelay: `${i * 0.18}s` }" class="wave" />
      </g>
      <!-- the user -->
      <g :class="['person', { walk: moving }]" transform="translate(268 150)">
        <circle cx="0" cy="0" r="24" fill="#ffb18c" />
        <path d="M-24 -6c2-22 46-24 48 0-8-8-22-12-48 0z" fill="#3b2a1e" />
        <rect x="-26" y="26" width="52" height="64" rx="22" fill="#2ee6a6" />
        <g class="legs"><rect x="-18" y="80" width="12" height="30" rx="6" fill="#1d1640" class="l1" /><rect x="6" y="80" width="12" height="30" rx="6" fill="#1d1640" class="l2" /></g>
      </g>
      <!-- darkness -->
      <rect width="520" height="300" fill="#05030f" :opacity="0.82 * (1 - light)" class="dark" />
    </svg>
    <figcaption>
      <span class="tag dev"><FactorIcon :name="device" :size="15" />{{ place }}</span>
      <span class="tag num">☀ {{ Math.round(lux) }} lux</span>
      <span class="tag num">♪ {{ Math.round(noiseDb) }} dB</span>
      <span v-if="moving" class="tag">walking</span>
    </figcaption>
  </figure>
</template>

<style scoped>
.scene { margin: 0; position: relative; border-radius: var(--r); overflow: hidden; border: 1px solid var(--line); }
svg { display: block; width: 100%; height: auto; }
.dark { transition: opacity .35s; }
.wave { transform-origin: center; animation: pulse 1.6s ease-out infinite; opacity: 0; }
@keyframes pulse { 0% { opacity: .9; transform: scale(.6); } 100% { opacity: 0; transform: scale(1.15); } }
.talk text { font: 700 11px var(--body); fill: #241d4a; }
.bubble { animation: bob 1.4s ease-in-out infinite; } .bubble.b2 { animation-delay: .6s; }
@keyframes bob { 50% { transform: translateY(-5px); } }
.person.walk { animation: step .5s ease-in-out infinite alternate; }
.person.walk .l1 { animation: leg .5s ease-in-out infinite alternate; transform-origin: -12px 80px; }
.person.walk .l2 { animation: leg .5s ease-in-out infinite alternate-reverse; transform-origin: 12px 80px; }
@keyframes step { to { transform: translate(268px, 144px); } }
@keyframes leg { from { transform: rotate(-18deg); } to { transform: rotate(18deg); } }
figcaption { position: absolute; left: 12px; bottom: 12px; display: flex; gap: 6px; flex-wrap: wrap; }
.tag.dev { display: inline-flex; align-items: center; gap: 6px; color: var(--ours); }
.tag { white-space: nowrap; flex: none; background: color-mix(in srgb, var(--bg) 80%, transparent); backdrop-filter: blur(6px); padding: 6px 10px; border-radius: 999px; font: 600 .78rem/1 var(--body); }
</style>
