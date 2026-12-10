<script setup>
// Simple line icons drawn for this site (factors, devices, networks).
defineProps({ name: { type: String, required: true }, size: { type: Number, default: 22 } });
</script>

<template>
  <svg :width="size" :height="size" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
       stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <template v-if="name === 'face'">
      <path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2" />
      <circle cx="9.5" cy="10" r=".6" fill="currentColor" /><circle cx="14.5" cy="10" r=".6" fill="currentColor" />
      <path d="M9 15c1.6 1.4 4.4 1.4 6 0" />
    </template>
    <template v-else-if="name === 'voice'">
      <rect x="9" y="3" width="6" height="11" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v3" />
    </template>
    <template v-else-if="name === 'keys'">
      <rect x="2.5" y="6" width="19" height="12" rx="2.5" />
      <path d="M6 10h.01M9.5 10h.01M13 10h.01M16.5 10h.01M7 14h10" />
    </template>
    <template v-else-if="name === 'finger'">
      <path d="M12 4a7 7 0 0 0-7 7v2M19 11a7 7 0 0 0-3-5.7M8.5 20c1-1.6 1.5-3.6 1.5-6v-3a2 2 0 0 1 4 0v2M14 17c.5-1 .9-2 1-3.2M17.5 18.5c.8-1.8 1.5-4 1.5-6.5M12 11v3c0 2.6-.7 5-2 7" />
    </template>
    <template v-else-if="name === 'FD'">
      <rect x="3" y="4" width="18" height="12" rx="2" /><path d="M8 20h8M12 16v4" />
    </template>
    <template v-else-if="name === 'PD'">
      <rect x="5" y="5" width="14" height="10" rx="1.5" /><path d="M3 19h18l-2-4H5z" />
    </template>
    <template v-else-if="name === 'HD'">
      <rect x="7" y="2.5" width="10" height="19" rx="2.5" /><path d="M11 18.5h2" />
    </template>
    <template v-else-if="name === 'WI'">
      <path d="M12 3v6M8 9h8v4a4 4 0 0 1-8 0zM12 17v4" />
    </template>
    <template v-else-if="name === 'WL'">
      <path d="M2.5 9a14 14 0 0 1 19 0M5.5 12.5a9.5 9.5 0 0 1 13 0M8.6 16a5 5 0 0 1 6.8 0" /><circle cx="12" cy="19.2" r=".9" fill="currentColor" />
    </template>
    <template v-else-if="name === 'CL'">
      <path d="M5 20v-3M10 20v-7M15 20v-11M20 20V4" />
    </template>
    <template v-else-if="name === 'walk'">
      <circle cx="13" cy="4.5" r="1.8" /><path d="M11 21l2-6-2.5-2.5L12 8l3 3 3 1M9.5 12.5 8 16l-3 1" />
    </template>
    <template v-else-if="name === 'sun'">
      <circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </template>
    <template v-else-if="name === 'wave'">
      <path d="M3 12h2M7 8v8M11 5v14M15 9v6M19 11v2M21 12h0" />
    </template>
    <template v-else>
      <circle cx="12" cy="12" r="8" />
    </template>
  </svg>
</template>
