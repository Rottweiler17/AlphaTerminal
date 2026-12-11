import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        terminal: {
          bg: "#090c12",
          panel: "#0f141e",
          border: "#1d2636",
          accent: "#3b82f6",
          bull: "#10b981",
          bear: "#ef4444",
          warn: "#f59e0b",
        },
      },
    },
  },
  plugins: [],
};

export default config;
