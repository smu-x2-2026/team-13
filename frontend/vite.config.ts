import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("/node_modules/")) {
            if (
              /\/(recharts|victory-vendor|d3-[^/]+|@reduxjs|react-redux)\//.test(
                id,
              )
            )
              return "charts";
            return "vendor";
          }
        },
      },
    },
  },
  server: {
    fs: { deny: ["**/.local/**", "**/.env*", "**/.git/**", "**/*.{crt,pem}"] },
  },
});
