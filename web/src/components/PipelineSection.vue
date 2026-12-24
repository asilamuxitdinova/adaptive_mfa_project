<script setup>
const STAGES = [
  { n: 1, t: "Data", c: "var(--finger)", d: "Public datasets, people kept apart between training and testing: 77,000 typists, LFW faces, VoxCeleb voices, 17 noisy places, phone motion sensors." },
  { n: 2, t: "Verifiers", c: "var(--ours)", d: "We trained a typing-rhythm LSTM; used FaceNet for faces and WeSpeaker for voices, a model that never heard our test speakers." },
  { n: 3, t: "Bad conditions", c: "var(--voice)", d: "Re-tested every login photo and recording in the dark (1 to 1000 lux), with motion blur, and in real background noise." },
  { n: 4, t: "Sensing", c: "var(--face)", d: "Detect walking from motion sensors; describe background sound with a pretrained AudioSet model. Light and loudness come straight from the phone." },
  { n: 5, t: "Learned trust", c: "var(--typing)", d: "The paper's device and network preferences × Youden's index of the error measured in the current situation." },
  { n: 6, t: "Selection", c: "var(--paper)", d: "The paper's selection rules plus one guard: skip a check whose predicted error is above 5%. Compared on 16,000 simulated logins." },
];
const LIMITS = [
  "Impostors are zero-effort: we did not model spoofing or replayed recordings, and checks are treated as independent.",
  "No public data exists for devices and networks, so those preferences, and fingerprint accuracy, stay as the paper assumed.",
  "Darkness is simulated with a camera noise model, so the lux scale is approximate; the shape of the curve is the robust part.",
  "The voice test has 10 speakers and 17 noise places; the harmful-noise detector is right about two times in three on new places.",
  "Our typing model improved from 2.49% to 2.04% error after we fixed a key-code bug and trained longer. Both changed together, so we cannot say how much each one helped.",
];
</script>

<template>
  <section id="how">
    <div class="wrap">
      <div class="section-head">
        <span class="eyebrow">How we built it</span>
        <h2>From datasets to a <span class="grad">smarter login</span></h2>
      </div>
      <ol class="track">
        <li v-for="s in STAGES" :key="s.n" :style="{ '--c': s.c }">
          <span class="badge num">{{ s.n }}</span>
          <h3>{{ s.t }}</h3>
          <p>{{ s.d }}</p>
        </li>
      </ol>
      <div class="card limits">
        <h3>What this study does not show</h3>
        <ul><li v-for="l in LIMITS" :key="l">{{ l }}</li></ul>
      </div>
      <div class="stack">
        <span class="chip" aria-pressed="false">Vue 3 front end</span>
        <span class="chip" aria-pressed="false">Go back end</span>
        <span class="chip" aria-pressed="false">Our typing LSTM, re-implemented in Go</span>
        <span class="chip" aria-pressed="false">PyTorch for training</span>
      </div>
    </div>
  </section>
</template>

<style scoped>
.grad { background: linear-gradient(90deg, var(--face), var(--paper), var(--typing)); -webkit-background-clip: text; background-clip: text; color: transparent; }
.track { list-style: none; margin: 0 0 28px; padding: 0; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; counter-reset: s; }
@media (max-width: 900px) { .track { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 560px) { .track { grid-template-columns: 1fr; } }
.track li { position: relative; padding: 22px; border-radius: var(--r); background: var(--card); border: 1px solid var(--line); display: grid; gap: 8px; align-content: start; overflow: hidden; }
.track li::after { content: ""; position: absolute; inset: auto -30px -30px auto; width: 110px; height: 110px; border-radius: 50%; background: var(--c); opacity: .14; }
.badge { width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; background: var(--c); color: #140f2b; font-weight: 700; }
.track p { color: var(--muted); font-size: .95rem; }
.limits ul { margin: 12px 0 0; padding-left: 20px; display: grid; gap: 8px; color: var(--muted); }
.stack { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 22px; }
.stack .chip { cursor: default; }
</style>
