// Small client for the Go server (server/api.go).
export async function api(path, body) {
  const res = await fetch(`/api/${path}`, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `The server answered ${res.status}.`);
  return data;
}

// Each factor and each method has its own colour throughout the site.
export const FACTOR = {
  Face: { label: "Face", color: "var(--face)", icon: "face" },
  Voice: { label: "Voice", color: "var(--voice)", icon: "voice" },
  Keystroke: { label: "Typing rhythm", color: "var(--typing)", icon: "keys" },
  Fingerprint: { label: "Fingerprint", color: "var(--finger)", icon: "finger" },
};

export const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;

export const safeStore = {
  get(key) { try { return JSON.parse(localStorage.getItem(key) || "null"); } catch { return null; } },
  set(key, v) { try { v == null ? localStorage.removeItem(key) : localStorage.setItem(key, JSON.stringify(v)); } catch { /* private mode */ } },
};

// Stable, cheerful colour per name (leaderboard avatars).
export function nameColor(name) {
  let h = 0;
  for (const ch of String(name)) h = (h * 31 + ch.codePointAt(0)) % 360;
  return `hsl(${h} 85% 66%)`;
}
