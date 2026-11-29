import { defineConfig } from "vite";

export default defineConfig({
  root: "demo",
  server: {
    port: 5173,
    strictPort: false,
  },
  optimizeDeps: {
    exclude: ["webgpu"],
  },
  build: {
    outDir: "../dist-demo",
    emptyOutDir: true,
    rollupOptions: {
      external: ["webgpu"],
    },
  },
});
