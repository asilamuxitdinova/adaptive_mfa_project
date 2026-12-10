<script setup>
import { computed, inject, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import confetti from "canvas-confetti";
import { api, nameColor, safeStore } from "../api.js";
import RhythmViz from "./RhythmViz.vue";
import SimGauge from "./SimGauge.vue";

const PROMPTS = [
  "the weather was cold but the coffee was warm", "please remember to lock the door when you leave",
  "we walked along the river until the sun went down", "a good password is long and hard to guess",
  "she sent the message before the meeting started", "the train to the city leaves every twenty minutes",
  "he forgot his keys on the table by the window", "learning to type fast takes a lot of practice",
  "my favourite place to study is the quiet library", "the students presented their project on friday",
  "our phones know more about us than we think", "it rained all night and the streets were empty",
];
const ENROL_N = 5;
const roomCount = inject("roomCount");

const me = ref(safeStore.get("tc-me"));
const room = ref(null);
const online = ref(true);
const step = ref(me.value ? "login" : "enrol");
const name = ref(me.value?.name ?? "");
const target = ref("");
const enrolled = ref([]);
const prompt = ref("");
const typed = ref("");
const keys = ref([]);
const live = ref(null);
const result = ref(null);
const error = ref("");
const busy = ref(false);
const box = ref(null);
let used = [], down = new Map(), liveTimer = 0, liveBusy = false, poll = 0;

const threshold = computed(() => room.value?.threshold ?? 0.46);
const others = computed(() => (room.value?.profiles ?? []).filter((p) => p.id !== me.value?.id));
const targetName = computed(() => others.value.find((p) => p.id === target.value)?.name ?? "");
const progress = computed(() => Math.min(1, typed.value.length / prompt.value.length));
const promptChars = computed(() => [...prompt.value].map((ch, i) => ({
  ch, state: i < typed.value.length ? (typed.value[i] === ch ? "ok" : "bad") : i === typed.value.length ? "next" : "rest",
})));
const rates = computed(() => {
  const r = room.value;
  const pc = (a, n) => (n ? Math.round((100 * a) / n) : null);
  return r ? { gen: pc(r.genuine.accepted, r.genuine.attempts), imp: pc(r.impostor.accepted, r.impostor.attempts) } : {};
});

function newPrompt() {
  const left = PROMPTS.filter((p) => !used.includes(p));
  const pool = left.length ? left : PROMPTS;
  prompt.value = pool[Math.floor(Math.random() * pool.length)];
  used.push(prompt.value);
  typed.value = ""; keys.value = []; down = new Map(); live.value = null; error.value = "";
  nextTick(() => box.value?.focus({ preventScroll: true }));
}

/* Each key: [keyCode, press_ms, release_ms], like the Aalto study's browser typing test. */
function onKeydown(e) {
  if (e.key === "Enter") { e.preventDefault(); submit(); return; }
  if (e.repeat || e.isComposing || e.keyCode === 229) return;
  down.set(e.code || e.key, [e.keyCode, e.timeStamp]);
}
function onKeyup(e) {
  const k = e.code || e.key, d = down.get(k);
  if (!d) return;
  down.delete(k);
  keys.value = [...keys.value, [d[0], d[1], e.timeStamp]].slice(0, 300);
  if (step.value !== "enrol" && keys.value.length >= 12) scheduleLive();
}
function scheduleLive() {
  clearTimeout(liveTimer);
  liveTimer = setTimeout(async () => {
    const id = step.value === "login" ? me.value?.id : target.value;
    if (!id || liveBusy) return;
    liveBusy = true;
    try { live.value = (await api("score", { profile_id: id, sample: keys.value })).score; } catch { /* keep typing */ }
    liveBusy = false;
  }, 200);
}

function celebrate(colors) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  confetti({ particleCount: 140, spread: 80, origin: { y: 0.65 }, colors });
}

async function submit() {
  error.value = "";
  if (typed.value.length < 0.8 * prompt.value.length) { error.value = "Type the whole sentence first."; return; }
  if (keys.value.length < 10) {
    error.value = "Your key presses were not recorded. Use a physical keyboard; on-screen keyboards and autocomplete do not report key timing.";
    newPrompt(); return;
  }
  busy.value = true;
  try {
    if (step.value === "enrol") {
      if (!name.value.trim()) { error.value = "Enter your name first."; return; }
      enrolled.value.push(keys.value);
      if (enrolled.value.length < ENROL_N) { newPrompt(); return; }
      try {
        me.value = await api("enrol", { name: name.value.trim(), samples: enrolled.value });
        safeStore.set("tc-me", me.value);
        celebrate(["#2ee6a6", "#45c4ff", "#a98bff"]);
        step.value = "login";
      } finally { enrolled.value = []; }
      newPrompt();
    } else {
      const attacking = step.value === "attack";
      const attacker = me.value?.name || name.value.trim();
      if (attacking && !attacker) { error.value = "Enter your name first."; return; }
      const r = await api("verify", { profile_id: attacking ? target.value : me.value.id, sample: keys.value, ...(attacking ? { attacker } : {}) });
      result.value = { ...r, who: attacking ? `${attacker} as ${targetName.value}` : me.value.name, attacking };
      live.value = r.score;
      if (r.accepted) celebrate(attacking ? ["#ff7eb6", "#ffd23f", "#ff7a59"] : ["#2ee6a6", "#45c4ff"]);
      const keep = live.value;
      newPrompt();
      live.value = keep;
    }
    refresh();
  } catch (e) { error.value = e.message; } finally { busy.value = false; }
}

async function forget() {
  try { await api("delete", { profile_id: me.value.id, token: me.value.token }); } catch { /* already gone */ }
  me.value = null; safeStore.set("tc-me", null); step.value = "enrol"; result.value = null; newPrompt(); refresh();
}

async function refresh() {
  try {
    room.value = await api("room"); online.value = true;
    roomCount.value = room.value.profiles.length;
    if (me.value && !room.value.profiles.some((p) => p.id === me.value.id)) { me.value = null; safeStore.set("tc-me", null); if (step.value === "login") step.value = "enrol"; }
    if (!others.value.some((p) => p.id === target.value)) target.value = others.value[0]?.id ?? "";
  } catch { online.value = false; }
}

function go(s) { if (s === "login" && !me.value) return; step.value = s; result.value = null; newPrompt(); }
watch(target, () => { live.value = null; });
onMounted(() => { newPrompt(); refresh(); poll = setInterval(() => { if (!document.hidden) refresh(); }, 3000); });
onBeforeUnmount(() => { clearInterval(poll); clearTimeout(liveTimer); });
const initials = (n) => n.split(/\s+/).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
</script>

<template>
  <section id="arena" class="arena">
    <div class="wrap">
      <div class="section-head">
        <span class="eyebrow">Live typing arena</span>
        <h2>Can you type like <span class="grad">someone else?</span></h2>
        <p>Everyone has a typing rhythm: how long each key is held, how fast the next one follows. Enrol with five short sentences, log in as yourself, then try to break into a friend's profile. Our keystroke model, trained on 77,000 typists, judges every attempt live. Use a physical keyboard. We keep only a 128-number summary of your rhythm, in memory, for 12 hours; never the keys you type.</p>
      </div>

      <p v-if="!online" class="card offline">The arena needs the project server, which is not reachable right now.</p>

      <div v-else class="layout">
        <div class="card play">
          <div class="steps" role="tablist" aria-label="Arena steps">
            <button v-for="(s, i) in [['enrol', 'Enrol'], ['login', 'Log in as you'], ['attack', 'Impersonate']]" :key="s[0]"
                    role="tab" class="step" :class="s[0]" :aria-selected="step === s[0]" :disabled="s[0] === 'login' && !me" @click="go(s[0])">
              <span class="n">{{ i + 1 }}</span>{{ s[1] }}
            </button>
          </div>

          <!-- enrolled summary -->
          <div v-if="step === 'enrol' && me" class="done">
            <p>You are enrolled as <strong>{{ me.name }}</strong>. Your five sentences matched each other at <span class="num">{{ me.self_similarity.toFixed(2) }}</span>.</p>
            <div class="row"><button class="btn" @click="go('login')">Log in as {{ me.name }}</button><button class="btn ghost" @click="forget">Delete my profile</button></div>
          </div>

          <template v-else>
            <div v-if="step === 'enrol'" class="row two">
              <label class="field"><span class="label">Your name, shown to the room</span>
                <input v-model="name" class="text" maxlength="24" autocomplete="off" placeholder="e.g. Asila" />
              </label>
              <div class="field"><span class="label">Sentence {{ enrolled.length + 1 }} of {{ ENROL_N }}</span>
                <div class="dots"><i v-for="k in ENROL_N" :key="k" :class="{ done: k <= enrolled.length, now: k === enrolled.length + 1 }"></i></div>
              </div>
            </div>
            <div v-else-if="step === 'attack'" class="row two">
              <label class="field"><span class="label">Break into</span>
                <select v-model="target" class="text" :disabled="!others.length">
                  <option v-for="p in others" :key="p.id" :value="p.id">{{ p.name }}</option>
                </select>
              </label>
              <label v-if="!me" class="field"><span class="label">Your name</span>
                <input v-model="name" class="text" maxlength="24" autocomplete="off" />
              </label>
            </div>
            <p v-if="step === 'attack' && !others.length" class="hint">Nobody else has enrolled yet. Ask the person next to you to enrol, then come back.</p>

            <div v-if="step !== 'attack' || others.length" class="typing">
              <div class="prompt" aria-hidden="true">
                <span v-for="(c, i) in promptChars" :key="i" :class="c.state">{{ c.ch }}</span>
              </div>
              <div class="bar"><i :style="{ width: progress * 100 + '%' }"></i></div>
              <textarea ref="box" v-model="typed" class="box" rows="2" spellcheck="false" autocomplete="off" autocapitalize="off"
                        :aria-label="`Type: ${prompt}. Press Enter when done.`" @keydown="onKeydown" @keyup="onKeyup" @paste.prevent></textarea>
              <RhythmViz :keys="keys" />
              <div class="row end">
                <span class="hint">Type the sentence above, then press Enter.</span>
                <button class="btn" :class="{ pink: step === 'attack' }" :disabled="busy" @click="submit">
                  {{ step === 'enrol' ? (enrolled.length + 1 < ENROL_N ? 'Next sentence' : 'Enrol me') : step === 'login' ? 'Log in' : 'Try to break in' }}
                </button>
              </div>
            </div>
          </template>
          <p v-if="error" class="warn" role="alert">{{ error }}</p>
        </div>

        <div class="side">
          <div v-if="step !== 'enrol'" class="card judge" aria-live="polite">
            <h3>{{ step === 'login' ? 'Is it really you?' : `Are you ${targetName || '…'}?` }}</h3>
            <SimGauge :score="live" :threshold="threshold" />
            <div v-if="result" class="verdict" :class="result.accepted ? (result.attacking ? 'fooled' : 'in') : 'out'">
              <strong>{{ result.accepted ? (result.attacking ? 'You fooled it!' : 'Welcome back!') : (result.attacking ? 'Caught you.' : 'Rejected') }}</strong>
              <span class="num">{{ result.who }} · {{ result.score.toFixed(3) }}</span>
            </div>
            <p v-else class="hint">The needle moves while you type. It must pass the white mark.</p>
          </div>

          <div class="card roomcard">
            <div class="row end"><h3>This room, live</h3><span class="hint">{{ room?.profiles.length ?? 0 }} enrolled</span></div>
            <div class="rates">
              <div class="rate ours"><span class="num">{{ rates.gen ?? '–' }}<small v-if="rates.gen !== null">%</small></span><p>real owners let in<br /><span class="hint">{{ room?.genuine.accepted ?? 0 }} of {{ room?.genuine.attempts ?? 0 }} · lab: 97%</span></p></div>
              <div class="rate bad"><span class="num">{{ rates.imp ?? '–' }}<small v-if="rates.imp !== null">%</small></span><p>impostors let in<br /><span class="hint">{{ room?.impostor.accepted ?? 0 }} of {{ room?.impostor.attempts ?? 0 }} · lab: 3%</span></p></div>
            </div>
            <h4>Fooled the model 🏆</h4>
            <ol class="board">
              <li v-for="(a, i) in room?.fooled ?? []" :key="'f' + i">
                <span class="av" :style="{ background: nameColor(a.attacker) }">{{ initials(a.attacker) }}</span>
                <span class="who">{{ a.attacker }} <span class="muted">as</span> {{ a.target }}</span><span class="num">{{ a.score.toFixed(2) }}</span>
              </li>
              <li v-if="!room?.fooled.length" class="empty">Nobody yet. Be the first.</li>
            </ol>
            <h4>Closest misses</h4>
            <ol class="board">
              <li v-for="(a, i) in room?.closest ?? []" :key="'c' + i">
                <span class="av" :style="{ background: nameColor(a.attacker) }">{{ initials(a.attacker) }}</span>
                <span class="who">{{ a.attacker }} <span class="muted">as</span> {{ a.target }}</span><span class="num">{{ a.score.toFixed(2) }}</span>
              </li>
              <li v-if="!room?.closest.length" class="empty">No attempts yet.</li>
            </ol>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>

<style scoped>
.arena { background: radial-gradient(1200px 500px at 85% 0%, color-mix(in srgb, var(--typing) 18%, transparent), transparent 70%), var(--bg-2); border-block: 1px solid var(--line); }
.grad { background: linear-gradient(90deg, var(--typing), var(--paper)); -webkit-background-clip: text; background-clip: text; color: transparent; }
.offline { color: var(--muted); }
.layout { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); gap: 22px; align-items: start; }
@media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
.play { display: grid; gap: 18px; }
.side { display: grid; gap: 22px; }
.steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
.step { display: flex; align-items: center; gap: 10px; padding: 12px; border-radius: 14px; border: 1px solid var(--line); background: var(--bg-2); color: var(--muted); cursor: pointer; font-weight: 700; text-align: left; }
.step .n { width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center; background: var(--card-2); font: 700 .85rem/1 var(--mono); flex: none; }
.step[aria-selected="true"] { color: var(--ink); border-color: var(--ink); }
.step.enrol[aria-selected="true"] .n { background: var(--ours); color: #062319; }
.step.login[aria-selected="true"] .n { background: var(--finger); color: #04202c; }
.step.attack[aria-selected="true"] .n { background: var(--paper); color: #33061b; }
.step:disabled { opacity: .4; cursor: not-allowed; }
@media (max-width: 520px) { .step { flex-direction: column; text-align: center; font-size: .8rem; } }
.row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
.row.end { justify-content: space-between; }
.row.two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
@media (max-width: 600px) { .row.two { grid-template-columns: 1fr; } }
.field { display: grid; gap: 8px; }
.dots { display: flex; gap: 6px; padding-top: 10px; }
.dots i { flex: 1; height: 8px; border-radius: 4px; background: var(--card-2); transition: background .3s; }
.dots i.done { background: var(--ours); } .dots i.now { background: var(--voice); }
.done { display: grid; gap: 14px; }
.typing { display: grid; gap: 12px; }
.prompt { font: 500 clamp(1.15rem, 2.4vw, 1.55rem)/1.5 var(--mono); padding: 16px 18px; border-radius: 14px; background: var(--bg); border: 1px solid var(--line); overflow-wrap: anywhere; }
.prompt .ok { color: var(--ours); } .prompt .bad { color: var(--bad); text-decoration: underline wavy; }
.prompt .rest { color: var(--dim); } .prompt .next { color: var(--ink); background: color-mix(in srgb, var(--voice) 30%, transparent); border-radius: 4px; }
.bar { height: 5px; border-radius: 3px; background: var(--card-2); overflow: hidden; }
.bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--ours), var(--finger), var(--typing)); transition: width .15s; }
.box { width: 100%; resize: none; padding: 14px; border-radius: 14px; border: 1.5px solid var(--line); background: var(--bg); color: var(--ink); font: 500 1.05rem/1.5 var(--mono); }
.box:focus { outline: none; border-color: var(--ours); box-shadow: 0 0 0 4px color-mix(in srgb, var(--ours) 20%, transparent); }
.judge { display: grid; gap: 12px; justify-items: center; text-align: center; }
.verdict { width: 100%; display: grid; gap: 4px; padding: 14px; border-radius: 14px; animation: bump .35s cubic-bezier(.3, 1.6, .5, 1); }
.verdict strong { font: 800 1.8rem/1 var(--display); }
.verdict.in { background: color-mix(in srgb, var(--ours) 18%, transparent); color: var(--ours); }
.verdict.fooled { background: color-mix(in srgb, var(--paper) 20%, transparent); color: var(--paper); }
.verdict.out { background: color-mix(in srgb, var(--bad) 16%, transparent); color: var(--bad); }
@keyframes bump { from { transform: scale(.85); opacity: 0; } to { transform: none; opacity: 1; } }
.roomcard { display: grid; gap: 12px; }
.rates { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.rate { border-radius: 14px; padding: 14px; background: var(--bg); border: 1px solid var(--line); display: grid; gap: 4px; }
.rate .num { font: 600 2.2rem/1 var(--mono); }
.rate small { font-size: 1rem; }
.rate.ours .num { color: var(--ours); } .rate.bad .num { color: var(--paper); }
.rate p { font-size: .85rem; font-weight: 600; }
h4 { margin: 6px 0 0; font: 700 .95rem/1.2 var(--display); }
.board { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.board li { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 12px; background: var(--bg); font-size: .9rem; animation: rise .4s both; }
.board .who { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.board .empty { color: var(--muted); justify-content: center; }
.av { width: 28px; height: 28px; border-radius: 9px; display: grid; place-items: center; font: 800 .72rem/1 var(--body); color: #160f2e; flex: none; }
</style>
