import { createReadStream, existsSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";

/** Serve local cached GGUF models from `.cache/models/` at `/models/<filename>` with HTTP Range support. */
function localModelsPlugin(): Plugin {
  const modelsDir = resolve(__dirname, ".cache/models");
  return {
    name: "local-gguf-models",
    configureServer(server) {
      if (server.httpServer && "keepAliveTimeout" in server.httpServer) {
        (server.httpServer as { keepAliveTimeout: number }).keepAliveTimeout = 60_000;
      }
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
        const total = stat.size;
        res.setHeader("Content-Type", "application/octet-stream");
        res.setHeader("Accept-Ranges", "bytes");
        res.setHeader("Cache-Control", "no-store");

        if (req.method === "HEAD") {
          res.setHeader("Content-Length", String(total));
          res.statusCode = 200;
          res.end();
          return;
        }

        const rangeHeader = req.headers.range;
        if (rangeHeader) {
          const m = /bytes=(\d+)-(\d*)/.exec(rangeHeader);
          if (m) {
            const start = Number(m[1]);
            const end = m[2] ? Math.min(Number(m[2]), total - 1) : total - 1;
            if (start >= total || start > end) {
              res.statusCode = 416;
              res.setHeader("Content-Range", `bytes */${total}`);
              res.end();
              return;
            }
            res.statusCode = 206;
            res.setHeader("Content-Range", `bytes ${start}-${end}/${total}`);
            res.setHeader("Content-Length", String(end - start + 1));
            createReadStream(filePath, { start, end }).pipe(res);
            return;
          }
        }

        res.setHeader("Content-Length", String(total));
        createReadStream(filePath).pipe(res);
      });
    },
  };
}

export default defineConfig({
  root: "demo",
  base: "./",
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
        flight: resolve(__dirname, "demo/flight.html"),
        kernels: resolve(__dirname, "demo/kernels.html"),
        chat: resolve(__dirname, "demo/chat.html"),
        diffusion: resolve(__dirname, "demo/diffusion.html"),
        depth: resolve(__dirname, "demo/depth.html"),
        fold: resolve(__dirname, "demo/fold.html"),
      },
      external: ["webgpu"],
    },
  },
});
