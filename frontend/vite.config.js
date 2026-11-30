// CS 6120 Final Project - Debate Arena
// Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)
//
// Vite configuration. During development the React dev server forwards
// /api requests to the Python backend on port 8000.

import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": "http://localhost:8000" },
  },
});
