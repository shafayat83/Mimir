import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        mimir: {
          dark: "#0b0f19",
          panel: "#111827",
          border: "#1f2937",
          accent: "#10b981", // Emerald green
          accentHover: "#059669",
          text: "#f3f4f6",
          muted: "#9ca3af",
        },
      },
    },
  },
  plugins: [],
};
export default config;

