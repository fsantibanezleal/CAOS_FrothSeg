// The classical tier C1..C7. C1/C3/C4 have validated in-browser twins; C2/C5/C6/C7 are canonical
// offline implementations whose committed replay is presented by the web.
// (data-pipeline/fslab/science/segment.py). Same provenance, running client-side in pure
// TypeScript so the App is a genuine multi-model workbench: pick a method, run it live on the selected frame, and
// compare against the pre-validated offline references.
//
// NOT "same method semantics". Three divergences from the offline lane are known and measured, and the
// AP-delta <= 0.03 parity gate in verification/classical-live-parity.json passes through all three, so it
// does not certify what this header used to claim:
//   1. slicMerge performs NO merging. It runs SLIC and relabels the superpixels ordered by mean intensity;
//      the offline slic_merge cuts a RAG by mean-colour distance, masks to the foreground and splits
//      disconnected components. C6 is offline-replay in the App, so nothing user-facing runs this path.
//   2. watershedImmersion is a DIFFERENT algorithm from the offline C2: here every regional minimum of the
//      gradient inside the foreground is a seed; offline the seeds are peak_local_max on the negated
//      gradient with a 2 px minimum separation, which drops the closely spaced minima this keeps.
//   3. removeSmall is off by one against Python. skimage 0.26 removes objects with area <= max_size;
//      removeSmall keeps area >= minArea, so an object of exactly the threshold area survives here and is
//      removed offline.
// Fixing any of the three moves live outputs and the parity artifact, so they are recorded here rather than
// silently patched; the claim is corrected to what the code does.
//
// A FOURTH divergence was found and FIXED on 2026-08-01, while moving C3 to the negated-grayscale surface
// and C7 to the constrained watershed (verification/phase1-adoption.json). The twin's `watershed` seeded its
// output with every marker pixel, including markers outside the froth foreground, and never cleared them, so
// it invented one instance per out-of-mask marker; skimage's masked watershed returns 0 outside the mask.
// C3's h-maxima markers sit on any bright speck anywhere in the frame, so C3 carried the whole error: the
// browser predicted 1.2420x the offline instance count in every parity run since the artifact was first
// committed, and the AP-delta gate hid it at 0.0193 because flooding the negated EDT merged the surplus
// markers into shared basins. Flooding the negated grayscale gave each surplus marker its own basin, the
// delta jumped to 0.0333 past the gate, and the bug surfaced. After the fix, C3 parity is the best it has
// ever been: AP delta 0.0020, browser-vs-offline mask IoU 0.9343, instance-count ratio 1.0011. The lesson is
// recorded, not just the fix: the gate did not catch a 24 percent instance-count error for as long as the
// two lanes were wrong in ways that cancelled.
//
// Provenance per method:
//   C1 otsu_cc              Otsu 1979 + connected components, the under-segmentation baseline.
//   C2 watershed_immersion  immersion watershed on the morphological gradient (Vincent-Soille 1991),
//                           the over-segmentation exhibit (a basin per highlight/dip).
//   C3 watershed_hmax       highlight-seeded h-maxima markers flooding the NEGATED IMAGE (Sadr-Kazemi &
//                           Cilliers 1997, markers and surface both) through marker-controlled flooding
//                           (Meyer 1994); both provenances are real.
//   C4 watershed_dt         distance-transform markers + marker-controlled watershed (Meyer 1994).
//   C5 watershed_hmin       H-minima suppression before flooding (Soille 2004).
//   C6 slic_merge           SLIC superpixels (Achanta 2012) + mean-intensity ordering, the non-watershed lane.
//   C7 valley_edge          lamella-valley constrained watershed (Wang 2003; Wang & Chen 2015 for the seam cue,
//                           Meyer 1994 for the flooding), the froth-specific method.

import {
  blackTophat, edt, fillSmallHoles, grayMorph, hMaxima, labelCC, morphGradient, otsuThreshold, peakLocalMax,
  removeSmall,
} from './gray';
import { watershed } from './watershed';

export type ClassicalMethod =
  | 'otsu_cc' | 'watershed_immersion' | 'watershed_hmax' | 'watershed_dt'
  | 'watershed_hmin' | 'slic_merge' | 'valley_edge';

export const CLASSICAL_METHODS: Array<{
  id: ClassicalMethod;
  label: string;
  note: string;
  lane: 'validated-live' | 'offline-replay';
}> = [
  { id: 'otsu_cc', label: 'Otsu + connected components', note: 'under-segments touching bubbles', lane: 'validated-live' },
  { id: 'watershed_immersion', label: 'Gradient immersion watershed', note: 'exposes highlight-driven over-segmentation', lane: 'offline-replay' },
  { id: 'watershed_hmax', label: 'Highlight-seeded watershed', note: 'uses bright highlights to seed marker-controlled flooding', lane: 'validated-live' },
  { id: 'watershed_dt', label: 'Distance-transform watershed', note: 'separates touching regions from distance peaks', lane: 'validated-live' },
  { id: 'watershed_hmin', label: 'H-minima watershed', note: 'suppresses shallow spurious basins', lane: 'offline-replay' },
  { id: 'slic_merge', label: 'SLIC + region-adjacency merge', note: 'tests a superpixel-based separation path', lane: 'offline-replay' },
  // Notes carry tier positions read from data/derived/method-benchmark.json methods[].test on 2026-08-01,
  // after the C3 flooding-depth correction: C3 mean_ap 0.2975, C7 0.2326, C4 0.1977, and C3 also holds PQ
  // 0.5423, boundary F 0.9236, BSD W1 2.037, count error 64.9 and d32 0.1098. Before that correction the
  // tier head was split, with C7 on AP/boundary F/count error and C4 on BSD W1; both of those notes were
  // true then and are false now. Neither C7 nor C4 changed: only C3 moved.
  { id: 'valley_edge', label: 'Lamella-valley constrained watershed', note: 'uses dark lamella valleys to constrain bubble separation', lane: 'offline-replay' },
];

export const LIVE_CLASSICAL_METHODS = CLASSICAL_METHODS.filter(
  (method) => method.lane === 'validated-live',
);

/** Froth foreground: bright bubble caps vs dark Plateau borders, Otsu-relative threshold + cleanup (mirrors
 *  the offline `_foreground`). */
export function foreground(gray: Float32Array, w: number, h: number): Uint8Array {
  const thr = otsuThreshold(gray) * 0.75;
  let fg: Uint8Array = new Uint8Array(w * h);
  for (let i = 0; i < gray.length; i++) fg[i] = gray[i] > thr ? 1 : 0;
  fg = fillSmallHoles(fg, w, h, 16);
  fg = removeSmall(fg, w, h, 12);
  return fg;
}

function markersFromCoords(coords: Array<[number, number]>, w: number, h: number): Int32Array {
  const m = new Int32Array(w * h);
  coords.forEach(([x, y], j) => { m[y * w + x] = j + 1; });
  return m;
}

function otsuCC(gray: Float32Array, w: number, h: number): Int32Array {
  return labelCC(foreground(gray, w, h), w, h).labels;
}

function watershedImmersion(gray: Float32Array, w: number, h: number): Int32Array {
  const fg = foreground(gray, w, h);
  const grad = morphGradient(gray, w, h);
  // marker-less: every regional minimum of the gradient becomes a basin (local-min plateaus), the over-seg exhibit
  const minima = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (!fg[i]) continue;
    let isMin = true;
    for (let dy = -1; dy <= 1 && isMin; dy++) for (let dx = -1; dx <= 1; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
      if (grad[ny * w + nx] < grad[i]) { isMin = false; break; }
    }
    if (isMin) minima[i] = 1;
  }
  const markers = labelCC(minima, w, h).labels;
  return watershed(grad, markers, fg, w, h);
}

// C3 floods the NEGATED IMAGE, not the negated distance transform. Adopted 2026-08-01 together with the
// offline default `C3_FLOODING_SURFACE = "neg_gray"`, because flooding the negated grayscale from h-maxima
// markers is the method Sadr-Kazemi & Cilliers 1997 (10.1016/S0892-6875(97)00094-0) publish, and that is
// the source the C3 registry entry already cites. Flooding -EDT made C3 differ from C4 only in its markers.
// Evidence: verification/phase1-adoption.json. This twin must stay on the same surface as the Python
// engine or verification/classical-live-parity.json goes stale.
// The depth moved 0.06 -> 0.12 on 2026-08-01 (offline `C3_H_MAXIMA`, evidence
// verification/r2-c3-flooding-depth.json). It was selected as the argmax of validation mean AP and
// confirmed on an untouched reserve slice. Both sides of the twin had carried 0.06, so the parity
// gate stayed green while the two engines agreed with each other on a value neither had re-derived. The adoption gained +0.0785 mean AP on the reserve slice at a stated cost
// of boundary recall, 0.9638 to 0.9524, worse on 60 of 64 images and better on none.
// CORRECTION 2026-08-02: this was published as a unit error and it is not one. The depth applies to
// the intensity image and never to the flooded surface, so the surface change cannot have altered
// its units; 0.12 is the argmax of validation mean AP, which is tuning. See CAOS_MANAGE
// plans/frothseg/research-2026-07-31/r2-correction-2026-08-02.md.
function watershedHmax(gray: Float32Array, w: number, h: number): Int32Array {
  const fg = foreground(gray, w, h);
  const domes = hMaxima(gray, w, h, 0.12);
  const { labels: markers, n } = labelCC(domes, w, h);
  if (n === 0) return watershedDt(gray, w, h);
  const surface = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i++) surface[i] = -gray[i];
  return watershed(surface, markers, fg, w, h);
}

function watershedDt(gray: Float32Array, w: number, h: number): Int32Array {
  const fg = foreground(gray, w, h);
  const dist = edt(fg, w, h);
  const peaks = peakLocalMax(dist, w, h, 4, fg);
  const markers = markersFromCoords(peaks, w, h);
  const surface = new Float32Array(dist.length);
  for (let i = 0; i < dist.length; i++) surface[i] = -dist[i];
  return watershed(surface, markers, fg, w, h);
}

function watershedHmin(gray: Float32Array, w: number, h: number): Int32Array {
  const fg = foreground(gray, w, h);
  const dist = edt(fg, w, h);
  let dmax = 0;
  for (let i = 0; i < dist.length; i++) if (dist[i] > dmax) dmax = dist[i];
  if (dmax <= 0) return new Int32Array(w * h);
  // h-minima of the negated normalized distance = h-maxima of the normalized distance
  const norm = new Float32Array(dist.length);
  for (let i = 0; i < dist.length; i++) norm[i] = dist[i] / dmax;
  const domes = hMaxima(norm, w, h, 0.08);
  const { labels: markers, n } = labelCC(domes, w, h);
  if (n === 0) return watershedDt(gray, w, h);
  const surface = new Float32Array(dist.length);
  for (let i = 0; i < dist.length; i++) surface[i] = -norm[i];
  return watershed(surface, markers, fg, w, h);
}

function slicMerge(gray: Float32Array, w: number, h: number): Int32Array {
  // SLIC (Achanta 2012) on (gray, x, y): grid-seeded k-means, compactness m, ~10 iterations; then relabel
  // ordered by mean intensity (mirroring the offline slic_merge remap).
  const nSeg = 400;
  const S = Math.max(4, Math.round(Math.sqrt((w * h) / nSeg)));
  const m = 8 / 255;                                     // compactness on the [0,1] gray scale
  interface C { x: number; y: number; g: number }
  const centers: C[] = [];
  for (let cy = S / 2; cy < h; cy += S) for (let cx = S / 2; cx < w; cx += S)
    centers.push({ x: cx, y: cy, g: gray[(cy | 0) * w + (cx | 0)] });
  const label = new Int32Array(w * h).fill(-1);
  const dist = new Float32Array(w * h).fill(Infinity);
  for (let it = 0; it < 10; it++) {
    dist.fill(Infinity);
    centers.forEach((c, k) => {
      const x0 = Math.max(0, (c.x - S) | 0), x1 = Math.min(w - 1, (c.x + S) | 0);
      const y0 = Math.max(0, (c.y - S) | 0), y1 = Math.min(h - 1, (c.y + S) | 0);
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const i = y * w + x;
        const dg = (gray[i] - c.g) / m;
        const dxy = Math.hypot(x - c.x, y - c.y) / S;
        const d = dg * dg + dxy * dxy;
        if (d < dist[i]) { dist[i] = d; label[i] = k; }
      }
    });
    const acc = centers.map(() => ({ x: 0, y: 0, g: 0, n: 0 }));
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const k = label[y * w + x];
      if (k < 0) continue;
      acc[k].x += x; acc[k].y += y; acc[k].g += gray[y * w + x]; acc[k].n++;
    }
    acc.forEach((a, k) => { if (a.n) { centers[k] = { x: a.x / a.n, y: a.y / a.n, g: a.g / a.n }; } });
  }
  // relabel 1..K ordered by mean intensity (the offline remap), 0 stays for unassigned
  const means = centers.map((c) => c.g);
  const order = means.map((g, k) => [g, k] as [number, number]).sort((a, b) => a[0] - b[0]).map(([, k]) => k);
  const remap = new Int32Array(centers.length);
  order.forEach((k, newIdx) => { remap[k] = newIdx + 1; });
  const out = new Int32Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = label[i] >= 0 ? remap[label[i]] : 0;
  return out;
}

// C7 grows the cleaned caps BACK to the seam ridge with a constrained watershed instead of returning the
// caps themselves. Adopted 2026-08-01 together with the offline default `C7_MODE = "watershed"`, because
// the C7 registry entry already calls C7 a constrained watershed and names Meyer 1994
// (10.1016/0165-1684(94)90060-4); subtracting the seam made every mask stop short of the seam centreline
// by construction. Evidence: verification/phase1-adoption.json. The honest cost, measured on both the
// test split and the reserve slice: d32 relative error gets WORSE, because larger caps move the Sauter
// mean diameter. Seam radius stays 3 and the watershed line stays off.
function valleyEdge(gray: Float32Array, w: number, h: number): Int32Array {
  const seams = blackTophat(gray, w, h, 3);
  let smax = 0;
  for (let i = 0; i < seams.length; i++) if (seams[i] > smax) smax = seams[i];
  const fg = foreground(gray, w, h);
  const caps = new Uint8Array(w * h);
  const thr = smax > 0 ? otsuThreshold(seams) : Infinity;
  for (let i = 0; i < caps.length; i++) caps[i] = fg[i] && seams[i] <= thr ? 1 : 0;
  const { labels: markers, n } = labelCC(removeSmall(caps, w, h, 8), w, h);
  if (n === 0) return markers;                       // no cap survives, nothing to flood from
  return watershed(seams, markers, fg, w, h);
}

const IMPL: Record<ClassicalMethod, (g: Float32Array, w: number, h: number) => Int32Array> = {
  otsu_cc: otsuCC,
  watershed_immersion: watershedImmersion,
  watershed_hmax: watershedHmax,
  watershed_dt: watershedDt,
  watershed_hmin: watershedHmin,
  slic_merge: slicMerge,
  valley_edge: valleyEdge,
};

/** Run one classical method live; returns the instance label map (0 = background). */
export function runClassical(method: ClassicalMethod, gray: Float32Array, w: number, h: number): Int32Array {
  return IMPL[method](gray, w, h);
}

/** Grey erosion used by callers that need a plain min filter (exported for tests). */
export const _grayErode = (g: Float32Array, w: number, h: number, r: number) => grayMorph(g, w, h, r, 'erode');
