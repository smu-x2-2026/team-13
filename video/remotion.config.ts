import path from "node:path";
import { Config } from "@remotion/cli/config";

// three.js draws with WebGL. Remotion recommends angle on a desktop.
Config.setChromiumOpenGlRenderer("angle");
Config.setVideoImageFormat("png");

// Files imported from ../frontend would otherwise load frontend's own React.
Config.overrideWebpackConfig((config) => ({
  ...config,
  resolve: {
    ...config.resolve,
    alias: {
      ...config.resolve?.alias,
      react: path.resolve("node_modules/react"),
      "react-dom": path.resolve("node_modules/react-dom"),
    },
  },
}));
