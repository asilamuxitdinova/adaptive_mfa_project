<script setup>
import { onMounted, provide, ref } from "vue";
import { api } from "./api.js";
import NavBar from "./components/NavBar.vue";
import HeroSection from "./components/HeroSection.vue";
import TypingArena from "./components/TypingArena.vue";
import SituationLab from "./components/SituationLab.vue";
import FindingsSection from "./components/FindingsSection.vue";
import PipelineSection from "./components/PipelineSection.vue";

// All result numbers come from the Go server (results/site_data.json).
const results = ref(null);
const loadError = ref("");
const roomCount = ref(0);
provide("results", results);
provide("roomCount", roomCount);

onMounted(async () => {
  try { results.value = await api("results"); } catch (e) { loadError.value = e.message; }
});
</script>

<template>
  <NavBar :room-count="roomCount" />
  <main id="top">
    <HeroSection />
    <p v-if="loadError" class="wrap warn">Could not load the results: {{ loadError }}</p>
    <TypingArena />
    <SituationLab />
    <FindingsSection />
    <PipelineSection />
  </main>
  <footer class="footer">
    <div class="wrap">
      <p><strong>Muxitdinova Asila · Ravshanova Sogdiana · Sayfiddinov Doniyor</strong></p>
      <p class="muted">Cyber Security Faculty, Computer Science Department, New Uzbekistan University</p>
      <p class="muted">Builds on A. K. Nag, A. Roy and D. Dasgupta, “An Adaptive Approach Towards the Selection of Multi-Factor Authentication,” IEEE SSCI 2015.</p>
      <p class="muted small">Vue front end · Go back end running our trained keystroke model · numbers from the project's result files<span v-if="results"> ({{ results.built }})</span>.</p>
    </div>
  </footer>
</template>

<style scoped>
.footer { border-top: 1px solid var(--line); padding-block: 40px 56px; background: var(--bg-2); }
.footer .wrap { display: grid; gap: 6px; }
.small { font-size: 0.82rem; }
</style>
