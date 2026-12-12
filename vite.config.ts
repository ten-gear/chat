import { defineConfig, type Connect, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const checkpoints = path.resolve(root, "checkpoints");

function serveCheckpoints(): Plugin {
    const serve: Connect.NextHandleFunction = (req, res, next) => {
        const url = req.url?.split("?")[0] ?? "";
        if (!url.startsWith("/checkpoints/"))
            return next();
        let rel = url.slice("/checkpoints/".length);
        try {
            rel = decodeURIComponent(rel);
        }
        catch {
            res.statusCode = 400;
            res.end();
            return;
        }
        if (rel.includes("\0")) {
            res.statusCode = 400;
            res.end();
            return;
        }
        const file = path.resolve(checkpoints, rel);
        if (file !== checkpoints && !file.startsWith(checkpoints + path.sep)) {
            res.statusCode = 403;
            res.end();
            return;
        }
        fs.stat(file, (error, stat) => {
            if (error || !stat.isFile()) {
                res.statusCode = 404;
                res.end();
                return;
            }
            res.statusCode = 200;
            res.setHeader("Content-Length", String(stat.size));
            res.setHeader("Content-Type", file.endsWith(".json") ? "application/json" : "application/octet-stream");
            fs.createReadStream(file).pipe(res);
        });
    };

    return {
        name: "serve-checkpoints",
        configureServer(server) {
            server.middlewares.use(serve);
        },
        configurePreviewServer(server) {
            server.middlewares.use(serve);
        },
    };
}

export default defineConfig({
    plugins: [react(), serveCheckpoints()],
    resolve: {
        alias: {
            webgpu: path.resolve(root, "src/webgpu-stub.ts"),
        },
    },
});
