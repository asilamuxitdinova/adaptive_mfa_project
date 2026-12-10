import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

// `npm run dev` proxies the API to the Go server (go run ./server from the project root).
export default defineConfig({
  plugins: [vue()],
  server: { proxy: { "/api": "http://127.0.0.1:8001" } },
  build: { outDir: "dist", emptyOutDir: true },
});
