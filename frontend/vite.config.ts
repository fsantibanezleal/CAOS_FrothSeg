import react from '@vitejs/plugin-react';
import { defineConfig, type Plugin } from 'vitest/config';
import { execSync } from 'node:child_process';
import { copyFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { THEME_BOOT_SCRIPT } from '@fasl-work/caos-app-shell/keys';

const VERSION = readFileSync(resolve(__dirname, '..', 'VERSION'), 'utf8').trim();
const product = JSON.parse(readFileSync(resolve(__dirname, '..', 'product.json'), 'utf8')) as {
  name: string;
  tagline: { en: string };
};

function commit(): string {
  if (process.env.GITHUB_SHA) return process.env.GITHUB_SHA;
  try {
    return execSync('git rev-parse HEAD', { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim();
  } catch {
    return 'unknown';
  }
}
const SHA = commit();

// GitHub Pages has no SPA fallback: a direct hit / refresh on a client route (e.g. /experiments) returns the
// host 404 page. Copying the built index.html to 404.html makes Pages serve the app for any unknown path so the
// React router can render deep links. Runs after the bundle is written, so 404.html carries the hashed assets.
function spaFallback(): Plugin {
  return {
    name: 'spa-404-fallback',
    apply: 'build',
    closeBundle() {
      const idx = resolve(__dirname, 'dist/index.html');
      if (existsSync(idx)) copyFileSync(idx, resolve(__dirname, 'dist/404.html'));
    },
  };
}

// The post-deploy gate reads this marker before accepting the release. Keeping it in
// the build itself makes a successful Pages upload distinguishable from an older CDN copy.
function buildIdentity(): Plugin {
  return {
    name: 'frothseg-build-identity',
    apply: 'build',
    writeBundle() {
      writeFileSync(
        resolve(__dirname, 'dist', 'build.json'),
        `${JSON.stringify({ version: VERSION, sha: SHA, built: new Date().toISOString() }, null, 2)}\n`,
      );
    },
  };
}

// Static SPA for GitHub Pages at frothseg.fasl-work.com (custom domain -> base '/', so assets + data resolve
// absolutely from root and work on every client route, not just '/').
export default defineConfig({
  base: process.env.VITE_BASE || '/',
  plugins: [
    react(),
    {
      name: 'frothseg-product-html',
      transformIndexHtml: (html) =>
        html
          .replaceAll('%PRODUCT_NAME%', product.name)
          .replaceAll('%PRODUCT_TAGLINE%', product.tagline.en)
          .replace('<!--caos-boot-->', `<script>${THEME_BOOT_SCRIPT}</script>`),
    },
    buildIdentity(),
    spaFallback(),
  ],
  define: {
    __APP_VERSION__: JSON.stringify(VERSION),
    __BUILD_ID__: JSON.stringify(SHA.slice(0, 7)),
  },
  resolve: { dedupe: ['react', 'react-dom', 'react-router'] },
  // @huggingface/transformers loads onnxruntime-web (wasm) via dynamic import; excluding it from esbuild
  // pre-bundling avoids the resolver choking on the wasm/worker entry points.
  optimizeDeps: { exclude: ['@huggingface/transformers'] },
  build: { target: 'esnext', outDir: 'dist', sourcemap: false },
  test: {
    environment: 'node',
    globals: true,
    include: ['src/**/*.test.ts', 'src/**/*.test.tsx'],
  },
});
