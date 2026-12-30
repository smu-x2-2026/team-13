// Starts the FabCheck backend and the Vite dev server for a recording, on
// ports of their own and with a database of their own, so that neither a
// server the user has running nor data/fabcheck_backend.db is touched.
import { spawn } from "node:child_process";
import { mkdirSync, rmSync } from "node:fs";
import { fileURLToPath } from "node:url";

const repo = fileURLToPath(new URL("../../", import.meta.url));
const frontend = fileURLToPath(new URL("../../frontend/", import.meta.url));
const work = fileURLToPath(new URL("../out/demo-work/", import.meta.url));

export const apiUrl = "http://127.0.0.1:8010";
export const appUrl = "http://127.0.0.1:5183";

async function ready(url, name, child) {
  for (let i = 0; i < 240; i++) {
    if (child.exitCode !== null)
      throw new Error(`${name} exited with code ${child.exitCode}`);
    try {
      if ((await fetch(url)).ok) return;
    } catch {
      // Not listening yet.
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(`${name} did not answer at ${url}`);
}

// Returns a function that stops both servers.
export async function startServers({ log = false } = {}) {
  mkdirSync(work, { recursive: true });
  const db = work.replaceAll("\\", "/") + "recording.db";
  // Every recording starts from an empty session list and default settings.
  rmSync(db, { force: true });
  const stdio = log ? "inherit" : "ignore";
  const backend = spawn(
    process.env.PYTHON || "python",
    ["-m", "uvicorn", "backend.main:app", "--port", "8010"],
    {
      cwd: repo,
      stdio,
      env: {
        ...process.env,
        DATABASE_URL: "sqlite:///" + db,
        CORS_ORIGINS: appUrl,
        DEMO_MODE: "false",
      },
    },
  );
  const vite = spawn(
    process.execPath,
    [
      "node_modules/vite/bin/vite.js",
      "--host",
      "127.0.0.1",
      "--port",
      "5183",
      "--strictPort",
    ],
    {
      cwd: frontend,
      stdio,
      env: { ...process.env, VITE_API_BASE_URL: apiUrl },
    },
  );
  const stop = () => {
    backend.kill();
    vite.kill();
  };
  try {
    await ready(apiUrl + "/api/health", "backend", backend);
    await ready(appUrl + "/", "frontend", vite);
  } catch (error) {
    stop();
    throw error;
  }
  return stop;
}
