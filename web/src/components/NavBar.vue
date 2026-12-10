<script setup>
defineProps({ roomCount: { type: Number, default: 0 } });
const links = [
  ["#arena", "Typing arena"],
  ["#lab", "Situation lab"],
  ["#findings", "Findings"],
  ["#how", "How we built it"],
];
</script>

<template>
  <header class="nav">
    <div class="wrap row">
      <a class="brand" href="#top" aria-label="Context-Aware MFA, back to top">
        <span class="logo" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
        Context-Aware MFA
      </a>
      <nav aria-label="Sections">
        <a v-for="[href, label] in links" :key="href" :href="href">{{ label }}</a>
      </nav>
      <a class="live" href="#arena" :title="`${roomCount} people enrolled in the typing arena`">
        <span class="dot" aria-hidden="true"></span>{{ roomCount }} in the room
      </a>
    </div>
  </header>
</template>

<style scoped>
.nav { position: sticky; top: env(safe-area-inset-top, 0px); z-index: 20; background: color-mix(in srgb, var(--bg) 78%, transparent); backdrop-filter: blur(14px); border-bottom: 1px solid var(--line); }
.row { display: flex; align-items: center; gap: 18px; padding-block: 12px; }
.brand { display: flex; align-items: center; gap: 10px; color: var(--ink); text-decoration: none; font: 800 1.05rem/1 var(--display); white-space: nowrap; }
.logo { display: grid; grid-template-columns: 1fr 1fr; gap: 3px; width: 22px; height: 22px; }
.logo i { border-radius: 4px; }
.logo i:nth-child(1) { background: var(--face); } .logo i:nth-child(2) { background: var(--voice); }
.logo i:nth-child(3) { background: var(--typing); } .logo i:nth-child(4) { background: var(--finger); }
nav { display: flex; gap: 4px; margin-left: auto; flex-wrap: wrap; }
nav a { color: var(--muted); text-decoration: none; font-weight: 600; font-size: 0.9rem; padding: 8px 12px; border-radius: 999px; }
nav a:hover { color: var(--ink); background: var(--card); }
.live { display: inline-flex; align-items: center; gap: 8px; font: 600 0.8rem/1 var(--mono); color: var(--ours); text-decoration: none; padding: 8px 12px; border: 1px solid color-mix(in srgb, var(--ours) 40%, transparent); border-radius: 999px; white-space: nowrap; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ours); box-shadow: 0 0 0 0 var(--ours); animation: ping 1.8s infinite; }
@keyframes ping { 0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--ours) 70%, transparent); } 100% { box-shadow: 0 0 0 10px transparent; } }
@media (max-width: 860px) { nav { display: none; } .live { margin-left: auto; } }
</style>
