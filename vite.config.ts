import { createReadStream, existsSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";

/** Serve local cached GGUF models from `.cache/models/` at `/models/<filename>`. */
function localModelsPlugin(): Plugin {
  const modelsDir = resolve(__dirname, ".cache/models");
  return {
    name: "local-gguf-models",
    configureServer(server) {
      server.middlewares.use("/models", (req, res, next) => {
        const clean = (req.url ?? "/").split("?")[0]!.replace(/^\/+/, "");
        if (!clean || clean.includes("..")) {
          next();
          return;
        }
        const filePath = resolve(modelsDir, clean);
        if (!filePath.startsWith(modelsDir) || !existsSync(filePath)) {
          next();
          return;
        }
        const stat = statSync(filePath);
        res.setHeader("Content-Type", "application/octet-stream");
        res.setHeader("Content-Length", String(stat.size));
        res.setHeader("Cache-Control", "public, max-age=3600");
        createReadStream(filePath).pipe(res);
      });
    },
  };
}

export default defineConfig({
  root: "demo",
  plugins: [localModelsPlugin()],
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
      input: {
        main: resolve(__dirname, "demo/index.html"),
        chat: resolve(__dirname, "demo/chat.html"),
      },
      external: ["webgpu"],
    },
  },
});
