import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("/node_modules/")) {
            // Loaded only with the lazy 3D wafer view.
            if (id.includes("/node_modules/three/")) return "three";
            // Used by the landing page, which must not pull in the charts.
            if (/\/node_modules\/(d3-contour|d3-array|internmap)\//.test(id))
              return "contour";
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
