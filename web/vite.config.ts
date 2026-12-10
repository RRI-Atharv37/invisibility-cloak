import { defineConfig } from "vite";

declare const process: { env: { GITHUB_ACTIONS?: string } };

export default defineConfig({
  // GitHub Pages serves a project site under the repository name.
  base: process.env.GITHUB_ACTIONS ? "/invisibility-cloak/" : "/",
  // The legal pages are imported from the repository root, one level above this project.
  server: { fs: { allow: [".."] } },
});
