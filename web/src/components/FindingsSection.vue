<script setup>
import { computed, inject, onMounted, ref } from "vue";
import { api, FACTOR, pct } from "../api.js";
import FactorIcon from "./FactorIcon.vue";
import HBars from "./HBars.vue";
import LineChart from "./LineChart.vue";

const results = inject("results");
const curves = ref(null);
onMounted(async () => { try { curves.value = await api("curves"); } catch { /* charts that need it stay hidden */ } });

const TABS = [
  { id: "accuracy", label: "Accuracy", stage: 2, color: "var(--ours)" },
  { id: "limits", label: "Breaking points", stage: 3, color: "var(--voice)" },
  { id: "sensing", label: "Sensing", stage: 4, color: "var(--finger)" },
  { id: "trust", label: "Trust", stage: 5, color: "var(--typing)" },
  { id: "showdown", label: "Showdown", stage: 6, color: "var(--paper)" },
];
const tab = ref("accuracy");
const r = computed(() => results.value);

const accuracy = computed(() => {
  const s = r.value?.stage2;
  if (!s) return [];
  return [
    { f: "Face", ours: s.face.model, paper: 0.068, note: `LFW, ${s.face.pairs.toLocaleString()} pairs` },
    { f: "Voice", ours: s.voice.model, paper: 0.06, note: `${s.voice.speakers} unseen speakers` },
    { f: "Keystroke", ours: s.keystroke.enrol["10"], paper: 0.018, note: `${s.keystroke.participants.toLocaleString()} unseen typists, 10 sentences` },
  ];
});
const enrolSeries = computed(() => {
  const e = r.value?.stage2.keystroke.enrol;
  if (!e) return [];
  const g = Object.keys(e).map(Number).sort((a, b) => a - b);
  return [
    { points: [[1, 1.8], [10, 1.8]], color: "var(--paper)", dashed: true, label: "paper assumed 1.8%", labelAt: 0, dx: 6, dy: -8 },
    { points: g.map((x) => [x, 100 * e[x]]), color: "var(--typing)", dots: true, label: pct(e["10"]), dx: -6, dy: -12, anchor: "end" },
  ];
});
const light = computed(() => (r.value?.face_degradation ?? []).filter((c) => c.condition === "light").sort((a, b) => a.level - b.level));
const blur = computed(() => {
  const d = r.value?.face_degradation ?? [];
  const clean = d.find((c) => c.condition === "clean");
  return clean ? [{ level: 0, eer: clean.eer }, ...d.filter((c) => c.condition === "blur")] : [];
});
const heat = computed(() => {
  const rows = (r.value?.voice_degradation ?? []).filter((v) => v.env !== "clean");
  const levels = [...new Set(rows.map((v) => v.db))].sort((a, b) => a - b);
  const at = (e, db) => rows.find((v) => v.env === e && v.db === db)?.eer ?? 0;
  const envs = [...new Set(rows.map((v) => v.env))].sort((a, b) => at(b, levels.at(-1)) - at(a, levels.at(-1)));
  const desc = (e) => r.value.trust.voice.environment_scores[e]?.description ?? e;
  return { levels, rows: envs.map((e) => ({ name: desc(e), cells: levels.map((l) => at(e, l)) })) };
});
const heatColor = (eer) => {
  const k = Math.min(1, Math.max(0, (eer - 0.014) / 0.12));
  return `hsl(${160 - k * 170} 85% ${58 + (1 - k) * 4}% / ${0.16 + k * 0.84})`;
};
const heatText = (eer) => ((eer - 0.014) / 0.12 > 0.35 ? "#140f2b" : "var(--ink)"); // dark text only on strong cells

const noiseRows = computed(() => {
  const n = r.value?.context.noise;
  if (!n) return [];
  return [
    { label: "Hand-made", value: 100 * n.handmade.unseen, color: "var(--dim)" },
    { label: "AudioSet AI", value: 100 * n.audioset_classes.unseen, color: "var(--finger)", strong: true },
  ];
});

const sum = computed(() => r.value?.selector.summary);
const ORDER = [["learned_guarded", "Ours", "var(--ours)"], ["paper_adaptive", "Paper's method", "var(--paper)"],
               ["optimal", "Static best", "var(--dim)"], ["random", "Random", "var(--face)"]];
const genuineRows = computed(() => sum.value ? ORDER.map(([k, l, c]) => ({ label: l, value: 100 * sum.value[k].genuine_pass, color: c, strong: k === "learned_guarded" })) : []);
const impostorRows = computed(() => sum.value ? ORDER.map(([k, l, c]) => ({ label: l, value: 100 * sum.value[k].impostor_accept, color: c, strong: k === "learned_guarded" })) : []);
const ratio = computed(() => sum.value ? sum.value.paper_adaptive.impostor_accept / sum.value.learned_guarded.impostor_accept : 0);
const walkRatio = computed(() => sum.value ? sum.value.paper_adaptive.by_situation.walking.impostor / sum.value.learned_guarded.by_situation.walking.impostor : 0);
</script>

<template>
  <section id="findings" class="findings">
    <div class="wrap">
      <div class="section-head">
        <span class="eyebrow">What we found</span>
        <h2>Five stages, <span class="grad">real numbers</span></h2>
        <p>Every number comes from public datasets, evaluated on people the models never saw during training.</p>
      </div>

      <div class="tabs" role="tablist" aria-label="Stages">
        <button v-for="t in TABS" :key="t.id" role="tab" class="tab" :aria-selected="tab === t.id" :style="{ '--c': t.color }" @click="tab = t.id">
          <span class="st">Stage {{ t.stage }}</span>{{ t.label }}
        </button>
      </div>

      <div v-if="r" class="panel" role="tabpanel">
        <!-- Stage 2 -->
        <div v-if="tab === 'accuracy'" class="pane">
          <div class="cards3">
            <div v-for="a in accuracy" :key="a.f" class="card acc" :style="{ '--c': FACTOR[a.f].color }">
              <span class="ic"><FactorIcon :name="FACTOR[a.f].icon" :size="26" /></span>
              <h3>{{ FACTOR[a.f].label }}</h3>
              <div class="vs"><span class="num big">{{ pct(a.ours, 2) }}</span><span class="muted">error</span></div>
              <p class="muted small">paper assumed <span class="num">{{ pct(a.paper) }}</span> · {{ a.note }}</p>
              <span class="badge" :class="{ worse: a.ours > a.paper }">{{ a.ours < a.paper ? `${(a.paper / a.ours).toFixed(1)}× better` : `${(a.ours / a.paper).toFixed(1)}× worse` }}</span>
            </div>
          </div>
          <div class="card chartcard">
            <h3>Typing gets better the more you enrol</h3>
            <LineChart :series="enrolSeries" :xdom="[1, 10]" :ydom="[0, 6]" :xticks="[1, 2, 5, 7, 10]" :yticks="[0, 2, 4, 6]"
                       :yfmt="(v) => v + '%'" xlabel="sentences typed at sign-up" ylabel="error (EER)" title="Typing error vs enrolled sentences" />
          </div>
        </div>

        <!-- Stage 3 -->
        <div v-else-if="tab === 'limits'" class="pane">
          <div class="cards2">
            <div class="card chartcard">
              <h3>Face: fine in a dim room, gone in the dark</h3>
              <LineChart :series="[{ points: light.map((c) => [c.level, 100 * (1 - c.face_found)]), color: 'var(--bad)', dots: true, label: 'no face found', labelAt: 0, dx: 8, dy: 4 },
                                   { points: light.map((c) => [c.level, 100 * c.eer]), color: 'var(--face)', dots: true, label: 'error', labelAt: 1, dx: 8, dy: -6 }]"
                         xlog :xdom="[1, 1000]" :ydom="[0, 60]" :xticks="[1, 3, 10, 30, 100, 300, 1000]" :yticks="[0, 20, 40, 60]" :band="[100, 1000]" band-label="paper's allowed range"
                         :yfmt="(v) => v + '%'" xlabel="light (lux)" ylabel="% of login photos" title="Face error vs light" />
            </div>
            <div class="card chartcard">
              <h3>Face: walking blurs the photo</h3>
              <LineChart :series="[{ points: blur.map((c) => [c.level, 100 * c.eer]), color: 'var(--face)', dots: true, label: 'walking ≈ 15 px', labelAt: 3, dx: -10, dy: -12, anchor: 'end' }]"
                         :xdom="[0, 25]" :ydom="[0, 15]" :xticks="[0, 5, 10, 15, 20, 25]" :yticks="[0, 5, 10, 15]"
                         :yfmt="(v) => v + '%'" xlabel="motion blur (pixels)" ylabel="face error (EER)" title="Face error vs motion blur" />
            </div>
          </div>
          <div class="card">
            <h3>Voice: it's not how loud, it's who is talking</h3>
            <p class="muted small">Voice error in 17 real places at 6 noise levels. A car at 70 dB changes nothing; a restaurant at 70 dB makes the error ten times worse.</p>
            <div class="heat table-wrap">
              <table>
                <thead><tr><th>Place</th><th v-for="l in heat.levels" :key="l" class="num">{{ l }} dB</th></tr></thead>
                <tbody>
                  <tr v-for="row in heat.rows" :key="row.name">
                    <td>{{ row.name }}</td>
                    <td v-for="(v, i) in row.cells" :key="i" class="cell num" :style="{ background: heatColor(v), color: heatText(v) }">{{ pct(v) }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <!-- Stage 4 -->
        <div v-else-if="tab === 'sensing'" class="pane cards2">
          <div class="card big-stat" style="--c: var(--ours)">
            <span class="ic"><FactorIcon name="walk" :size="30" /></span>
            <span class="num huge">{{ pct(r.context.motion.forest) }}</span>
            <h3>Walking or still?</h3>
            <p class="muted">Detected from phone motion sensors, tested on people the model never saw. Even a one-line "is the phone shaking?" rule gets {{ pct(r.context.motion.rule) }}.</p>
          </div>
          <div class="card">
            <h3>Is this background noise bad for voice?</h3>
            <p class="muted small">Tested in places the model has never heard (50% = coin flip). Hand-made sound features memorised the training places; a pretrained AudioSet model recognises crowds of talking people anywhere.</p>
            <HBars :rows="noiseRows" :min="0" :max="100" :fmt="(v) => v.toFixed(1) + '%'" title="Harmful-noise detection on unseen places" />
            <p class="hint">50% would be a coin flip.</p>
          </div>
        </div>

        <!-- Stage 5 -->
        <div v-else-if="tab === 'trust'" class="pane">
          <p class="lead">Trust = the paper's device and network preference × <strong>(1 − 2 × measured error)</strong>. That factor is Youden's index: 1 for a perfect check, 0 for a coin flip. The paper's on/off rules (pink) switch a check off completely; ours fades it out as the measured error grows.</p>
          <div v-if="curves" class="cards3">
            <div class="card chartcard">
              <h3>Face vs light</h3>
              <LineChart :series="[{ points: curves.face_paper, color: 'var(--paper)', width: 2.5 },
                                   { points: curves.face_walking, color: 'var(--face)', dashed: true },
                                   { points: curves.face_still, color: 'var(--ours)', label: 'ours', labelAt: 30, dx: 0, dy: -10 }]"
                         xlog :xdom="[1, 2000]" :ydom="[0, 1.8]" :xticks="[1, 10, 100, 1000]" :yticks="[0, 0.5, 1, 1.5]" :yfmt="(v) => v.toFixed(1)"
                         xlabel="light (lux)" ylabel="trust" title="Face trust vs light" />
              <p class="hint">dashed: walking · pink: paper</p>
            </div>
            <div class="card chartcard">
              <h3>Voice vs noise</h3>
              <LineChart :series="[{ points: curves.voice_paper, color: 'var(--paper)', width: 2.5 },
                                   { points: curves.voice.babble, color: 'var(--face)', label: 'babble', dx: -4, dy: 16, anchor: 'end' },
                                   { points: curves.voice.steady, color: 'var(--ours)', label: 'steady', dx: -4, dy: -10, anchor: 'end' }]"
                         :xdom="[30, 75]" :ydom="[0, 1.8]" :xticks="[30, 45, 60, 75]" :yticks="[0, 0.5, 1, 1.5]" :yfmt="(v) => v.toFixed(1)"
                         xlabel="background noise (dB)" ylabel="trust" title="Voice trust vs noise" />
              <p class="hint">pink: paper's 60 dB rule</p>
            </div>
            <div class="card chartcard">
              <h3>Typing vs enrolment</h3>
              <LineChart :series="[{ points: [[1, curves.keystroke_paper], [10, curves.keystroke_paper]], color: 'var(--paper)', width: 2.5 },
                                   { points: curves.keystroke, color: 'var(--typing)', label: 'ours', dx: -4, dy: 16, anchor: 'end' }]"
                         :xdom="[1, 10]" :ydom="[0, 1.8]" :xticks="[1, 4, 7, 10]" :yticks="[0, 0.5, 1, 1.5]" :yfmt="(v) => v.toFixed(1)"
                         xlabel="sentences enrolled" ylabel="trust" title="Typing trust vs enrolment" />
              <p class="hint">pink: paper's fixed value</p>
            </div>
          </div>
        </div>

        <!-- Stage 6 -->
        <div v-else class="pane">
          <div class="banner">
            <span class="num huge">{{ ratio.toFixed(1) }}×</span>
            <p><strong>fewer impostors get in</strong> than with the paper's method, while real users get in almost as often ({{ pct(sum.learned_guarded.genuine_pass) }} vs {{ pct(sum.paper_adaptive.genuine_pass) }}). Measured on {{ r.selector.triggers.toLocaleString() }} simulated logins across random situations, each scored with the error rates we measured.</p>
          </div>
          <div class="cards2">
            <div class="card"><h3>Real users who get in</h3><HBars :rows="genuineRows" :min="85" :max="100" :fmt="(v) => v.toFixed(1) + '%'" title="Genuine acceptance" /></div>
            <div class="card"><h3>Impostors who get in</h3><HBars :rows="impostorRows" :min="0" :max="0.08" :fmt="(v) => v.toFixed(3) + '%'" title="Impostor acceptance" /></div>
          </div>
          <div class="card">
            <p><strong>Why:</strong> the paper's on/off rules switch off so many checks that in <span class="num">{{ pct(sum.paper_adaptive.no_set_rate) }}</span> of logins no set is strong enough (ours: <span class="num">{{ pct(sum.learned_guarded.no_set_rate) }}</span>). When the user walks, it drops face and voice completely and lets impostors in <span class="num">{{ walkRatio.toFixed(0) }}×</span> more often than ours.</p>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.findings { background: radial-gradient(900px 480px at 10% 10%, color-mix(in srgb, var(--finger) 14%, transparent), transparent 70%); }
.grad { background: linear-gradient(90deg, var(--ours), var(--voice)); -webkit-background-clip: text; background-clip: text; color: transparent; }
.tabs { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 22px; }
.tab { display: grid; gap: 2px; text-align: left; padding: 12px 18px; border-radius: 16px; border: 1.5px solid var(--line); background: var(--card); cursor: pointer; font: 700 1rem/1.1 var(--display); color: var(--muted); transition: all .2s; }
.tab .st { font: 600 .68rem/1 var(--mono); letter-spacing: .1em; text-transform: uppercase; }
.tab[aria-selected="true"] { color: #140f2b; background: var(--c); border-color: var(--c); box-shadow: 0 12px 30px -14px var(--c); transform: translateY(-2px); }
.pane { display: grid; gap: 20px; animation: rise .45s both; }
.cards2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
.cards3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 20px; }
@media (max-width: 900px) { .cards2, .cards3 { grid-template-columns: 1fr; } }
.chartcard { display: grid; gap: 10px; }
.acc { display: grid; gap: 8px; border-top: 4px solid var(--c); position: relative; }
.ic { width: 46px; height: 46px; border-radius: 14px; display: grid; place-items: center; background: var(--c); color: #140f2b; }
.vs { display: flex; align-items: baseline; gap: 8px; }
.big { font-size: 2.4rem; font-weight: 600; color: var(--c); }
.huge { font-size: clamp(2.6rem, 6vw, 4.2rem); font-weight: 600; color: var(--c, var(--paper)); line-height: 1; }
.small { font-size: .88rem; }
.badge { justify-self: start; font: 700 .78rem/1 var(--mono); padding: 7px 10px; border-radius: 999px; background: color-mix(in srgb, var(--ours) 20%, transparent); color: var(--ours); }
.badge.worse { background: color-mix(in srgb, var(--voice) 20%, transparent); color: var(--voice); }
.big-stat { display: grid; gap: 10px; align-content: start; }
.heat { margin-top: 12px; }
.heat td.cell { text-align: center; font-size: .78rem; font-weight: 600; border-bottom: 2px solid var(--bg); }
.heat td:first-child { white-space: nowrap; }
.lead { color: var(--muted); max-width: 70ch; }
.banner { display: flex; gap: 22px; align-items: center; flex-wrap: wrap; padding: 26px; border-radius: var(--r); background: linear-gradient(110deg, color-mix(in srgb, var(--ours) 22%, var(--card)), color-mix(in srgb, var(--paper) 18%, var(--card))); border: 1px solid var(--line); }
.banner .huge { color: var(--ours); }
.banner p { max-width: 60ch; font-size: 1.05rem; }
</style>
