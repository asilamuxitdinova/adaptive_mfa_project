<script setup>
import { computed, inject, onMounted, reactive, ref, watch } from "vue";
import { api, FACTOR, pct } from "../api.js";
import FactorIcon from "./FactorIcon.vue";
import SceneView from "./SceneView.vue";

const results = inject("results");
const envs = computed(() => Object.entries(results.value?.trust.voice.environment_scores ?? {})
  .map(([code, v]) => ({ code, ...v })).sort((a, b) => a.description.localeCompare(b.description)));

const PRESETS = [
  { name: "Office desk", emoji: "💼", device: "FD", medium: "WI", lux: 300, noise_db: 40, env: "OOFFICE", moving: false },
  { name: "Dim living room", emoji: "🛋️", device: "HD", medium: "WL", lux: 30, noise_db: 40, env: "DLIVING", moving: false },
  { name: "Bed at night", emoji: "🌙", device: "HD", medium: "WL", lux: 3, noise_db: 32, env: "DLIVING", moving: false },
  { name: "Walking downtown", emoji: "🚶", device: "HD", medium: "CL", lux: 1000, noise_db: 66, env: "STRAFFIC", moving: true },
  { name: "In a car", emoji: "🚗", device: "HD", medium: "CL", lux: 200, noise_db: 70, env: "TCAR", moving: false },
  { name: "Loud restaurant", emoji: "🍝", device: "HD", medium: "WL", lux: 150, noise_db: 72, env: "PRESTO", moving: false },
];
const DEVICES = [["FD", "Desktop"], ["PD", "Laptop"], ["HD", "Phone"]];
const MEDIA = [["WI", "Wired"], ["WL", "Wi-Fi"], ["CL", "Cellular"]];

const ctx = reactive({ device: "HD", medium: "WL", lux: 30, noise_db: 40, env: "DLIVING", moving: false, enrolled: 5 });
const preset = ref("Dim living room");
const out = ref(null);
const prev = reactive({ ours: [], paper: [] });
const logins = ref(0);
const error = ref("");

const luxSlider = computed({
  get: () => Math.round((1000 * Math.log10(Math.max(1, ctx.lux))) / Math.log10(2000)),
  set: (v) => { ctx.lux = Math.round(Math.pow(10, (v / 1000) * Math.log10(2000))); },
});
const envInfo = computed(() => results.value?.trust.voice.environment_scores[ctx.env] ?? { babble: 0.03, water_wind: 0, description: "" });
const place = computed(() => PRESETS.find((p) => p.name === preset.value)?.name ?? "Your situation");

function apply(p) {
  const { name, emoji, ...situation } = p; // eslint-disable-line no-unused-vars
  preset.value = name;
  Object.assign(ctx, situation);
}

let timer = 0;
async function decide(advance) {
  try {
    const body = { context: { ...ctx, babble: envInfo.value.babble, water_wind: envInfo.value.water_wind },
                   previous: advance ? { ...prev } : { ours: [], paper: [] } };
    delete body.context.env;
    const r = await api("select", body);
    prev.ours = r.ours.set; prev.paper = r.paper.set;
    out.value = r; error.value = "";
  } catch (e) { error.value = e.message; }
}
watch(ctx, () => { logins.value = 0; clearTimeout(timer); timer = setTimeout(() => decide(false), 90); }, { deep: true });
watch(() => results.value, () => decide(false));
onMounted(() => decide(false));
function nextLogin() { logins.value++; decide(true); }
function manual() { preset.value = ""; }

const tiles = (which) => FACTORS_ORDER.map((f) => {
  const info = out.value?.factors.find((x) => x.name === f);
  const chosen = out.value?.[which].set.includes(f);
  const blocked = which === "paper" ? info?.paper_rule : info?.guarded ? "error above 5%" : "";
  return { f, chosen, blocked, eer: info?.eer ?? 0 };
});
const FACTORS_ORDER = ["Face", "Voice", "Keystroke", "Fingerprint"];
const width = (t) => `${Math.min(100, (100 * t) / (out.value?.u_max ?? 3.97))}%`;
const reqPos = computed(() => `${(100 * (out.value?.required ?? 2.5)) / (out.value?.u_max ?? 3.97)}%`);
const fmtImp = (x) => (x < 0.0001 ? "< 0.01%" : pct(x, 2));
</script>

<template>
  <section id="lab">
    <div class="wrap">
      <div class="section-head">
        <span class="eyebrow">Situation lab</span>
        <h2>Change the world. <span class="grad">Watch the login change.</span></h2>
        <p>Both methods follow the paper's rules: reach a trust of 2.5 with as few checks as possible and never ask for the same set twice in a row. The paper trusts each check by fixed rules; ours trusts it by the error rate we measured in exactly this situation. Every decision here comes live from our Go server.</p>
      </div>

      <div class="presets" role="group" aria-label="Example situations">
        <button v-for="p in PRESETS" :key="p.name" class="chip" :aria-pressed="preset === p.name" @click="apply(p)">
          <span aria-hidden="true">{{ p.emoji }}</span>{{ p.name }}
        </button>
      </div>

      <div class="grid">
        <div class="card controls" @input="manual">
          <div class="field"><span class="label">Device</span>
            <div class="seg"><button v-for="[k, n] in DEVICES" :key="k" class="chip" :aria-pressed="ctx.device === k" @click="ctx.device = k; manual()"><FactorIcon :name="k" :size="17" />{{ n }}</button></div>
          </div>
          <div class="field"><span class="label">Network</span>
            <div class="seg"><button v-for="[k, n] in MEDIA" :key="k" class="chip" :aria-pressed="ctx.medium === k" @click="ctx.medium = k; manual()"><FactorIcon :name="k" :size="17" />{{ n }}</button></div>
          </div>
          <label class="field"><span class="label">Light <span class="num">{{ ctx.lux }} lux</span></span>
            <input v-model.number="luxSlider" type="range" min="0" max="1000" class="lux" />
            <span class="hint">1 moonlit room · 30 dim living room · 300 office · 1000+ daylight</span>
          </label>
          <label class="field"><span class="label">Background noise <span class="num">{{ ctx.noise_db }} dB</span></span>
            <input v-model.number="ctx.noise_db" type="range" min="30" max="75" class="noise" />
          </label>
          <label class="field"><span class="label">What the background sounds like</span>
            <select v-model="ctx.env" class="text"><option v-for="e in envs" :key="e.code" :value="e.code">{{ e.description[0].toUpperCase() + e.description.slice(1) }}</option></select>
            <span class="hint">Other voices: <strong>{{ envInfo.babble >= 0.4 ? 'lots' : envInfo.babble >= 0.15 ? 'some' : 'almost none' }}</strong> (AudioSet babble score {{ envInfo.babble.toFixed(2) }})</span>
          </label>
          <label class="toggle"><input v-model="ctx.moving" type="checkbox" /><span class="sw" aria-hidden="true"></span>User is walking</label>
          <label class="field"><span class="label">Typing samples enrolled <span class="num">{{ ctx.enrolled }}</span></span>
            <input v-model.number="ctx.enrolled" type="range" min="1" max="10" class="keys" />
          </label>
        </div>

        <div class="right">
          <SceneView :lux="ctx.lux" :noise-db="ctx.noise_db" :babble="envInfo.babble" :moving="ctx.moving" :device="ctx.device" :place="place" />
          <p v-if="error" class="warn">{{ error }}</p>
          <div v-if="out" class="decisions">
            <div v-for="which in ['ours', 'paper']" :key="which" class="card decision" :class="which">
              <h3>{{ which === 'ours' ? 'Our method asks for' : "Paper's method asks for" }}</h3>
              <div class="tiles">
                <div v-for="t in tiles(which)" :key="t.f" class="tile" :class="{ on: t.chosen, off: t.blocked }" :style="{ '--c': FACTOR[t.f].color }" :title="t.blocked ? `${FACTOR[t.f].label}: ${t.blocked}` : FACTOR[t.f].label">
                  <FactorIcon :name="FACTOR[t.f].icon" :size="24" />
                  <span class="tname">{{ FACTOR[t.f].label }}</span>
                  <span class="num terr">{{ t.blocked ? '✕' : pct(t.eer) }}</span>
                </div>
              </div>
              <div class="meter">
                <div class="track"><i :style="{ width: width(out[which].trust) }"></i><b :style="{ left: reqPos }"></b></div>
                <div class="legend num"><span>trust {{ out[which].trust.toFixed(2) }}</span><span>needed {{ out.required }}</span></div>
              </div>
              <div class="odds">
                <div><span class="num">{{ pct(out[which].genuine) }}</span><span class="hint">real user gets in</span></div>
                <div><span class="num">{{ fmtImp(out[which].impostor) }}</span><span class="hint">impostor gets in</span></div>
              </div>
              <p v-if="!out[which].ok" class="warn">{{ out[which].repeat_only ? 'Only the previous set is strong enough, so it must repeat it.' : 'No set of checks is strong enough here; it uses the best it has.' }}</p>
            </div>
          </div>
          <div class="row">
            <button class="btn" @click="nextLogin">Next login, same situation</button>
            <span class="hint" v-if="logins">Login {{ logins + 1 }} here: neither method repeats its last set.</span>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.grad { background: linear-gradient(90deg, var(--voice), var(--face)); -webkit-background-clip: text; background-clip: text; color: transparent; }
.presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
.grid { display: grid; grid-template-columns: minmax(0, 340px) minmax(0, 1fr); gap: 22px; align-items: start; }
@media (max-width: 920px) { .grid { grid-template-columns: 1fr; } }
.controls { display: grid; gap: 18px; }
.field { display: grid; gap: 8px; }
.seg { display: flex; flex-wrap: wrap; gap: 6px; }
.seg .chip { padding: 8px 11px; font-size: .82rem; }
.lux { accent-color: var(--voice); } .noise { accent-color: var(--face); } .keys { accent-color: var(--typing); }
.toggle { display: flex; align-items: center; gap: 12px; font-weight: 600; cursor: pointer; }
.toggle input { position: absolute; opacity: 0; }
.sw { width: 46px; height: 26px; border-radius: 13px; background: var(--card-2); position: relative; transition: background .2s; flex: none; }
.sw::after { content: ""; position: absolute; top: 3px; left: 3px; width: 20px; height: 20px; border-radius: 50%; background: var(--ink); transition: transform .2s; }
.toggle input:checked + .sw { background: var(--ours); }
.toggle input:checked + .sw::after { transform: translateX(20px); }
.toggle input:focus-visible + .sw { outline: 3px solid var(--voice); outline-offset: 2px; }
.right { display: grid; gap: 18px; min-width: 0; }
.decisions { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
@media (max-width: 640px) { .decisions { grid-template-columns: 1fr; } }
.decision { display: grid; gap: 14px; border-top: 4px solid; }
.decision.ours { border-top-color: var(--ours); } .decision.ours h3 { color: var(--ours); }
.decision.paper { border-top-color: var(--paper); } .decision.paper h3 { color: var(--paper); }
.tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
.tile { display: grid; justify-items: center; gap: 4px; padding: 10px 4px; border-radius: 14px; border: 1.5px solid var(--line); color: var(--dim); text-align: center; transition: all .25s; }
.tile .tname { font: 600 .68rem/1.1 var(--body); }
.tile .terr { font-size: .7rem; }
.tile.on { color: #140f2b; background: var(--c); border-color: var(--c); box-shadow: 0 10px 24px -12px var(--c); transform: translateY(-2px); }
.tile.off { opacity: .45; text-decoration: line-through; border-style: dashed; }
.meter { display: grid; gap: 6px; }
.track { position: relative; height: 12px; border-radius: 6px; background: var(--card-2); }
.track i { position: absolute; inset: 0 auto 0 0; border-radius: 6px; transition: width .4s; }
.ours .track i { background: linear-gradient(90deg, var(--finger), var(--ours)); }
.paper .track i { background: linear-gradient(90deg, var(--typing), var(--paper)); }
.track b { position: absolute; top: -4px; bottom: -4px; width: 3px; border-radius: 2px; background: var(--ink); }
.legend { display: flex; justify-content: space-between; font-size: .75rem; color: var(--muted); }
.odds { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.odds div { display: grid; gap: 2px; padding: 10px; border-radius: 12px; background: var(--bg); }
.odds .num { font-size: 1.2rem; font-weight: 600; }
.row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
</style>
