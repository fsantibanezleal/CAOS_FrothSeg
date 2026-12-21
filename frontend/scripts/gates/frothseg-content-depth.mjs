/** ADR-0017 section 2, the content-depth rubric, measured instead of judged.
 *
 *  The ADR states per-page floors and they are numeric, so there is no reason for anyone to
 *  eyeball whether a page is "deep enough". Its own reference totals across the five RotorVitals
 *  doc pages are ~82 dense bilingual paragraphs, 34 captioned equations, ~10 hand-authored SVGs,
 *  14 honest callouts and 24 DOI-verified references.
 *
 *  Measured on FrothSeg before this gate existed: Introduction 757 words, Methodology 449,
 *  Implementation 300, Experiments 343, Benchmark 358. Every one of those passed CI, because
 *  nothing was checking. "A two-line tab is an automatic FAIL" was in the ADR the whole time.
 *
 *  A "dense paragraph" is counted as a <p> of at least 40 words, which is the smallest thing the
 *  ADR's phrase "rigorous, hundreds-of-words explanation" could charitably mean.
 */
import { chromium } from 'playwright';

const BASE = process.env.FS_BASE || 'http://localhost:4627';
const DENSE_WORDS = 40;

/** Per-page floors, quoted from ADR-0017 section 2. */
const FLOORS = {
  introduction: {
    sections: 5, equations: 3, svgs: 1, honest: 1, refsBlocks: 5, minTopTabs: 2, minLeafTabs: 6,
    note: '>=5 deep sections, >=3 captioned equations, 1 honest callout, inline Refs in EVERY section',
  },
  methodology: {
    minTopTabs: 6, maxTopTabs: 6, minLeafTabs: 11, equations: 12, svgs: 6, honest: 6, refsBlocks: 6, densePerTab: 4,
    note: '>=6 method-family tabs; each >=4 dense paragraphs, >=2 captioned equations, >=1 SVG, 1 honest callout, 1 Refs',
  },
  implementation: {
    minTopTabs: 5, maxTopTabs: 6, minLeafTabs: 8, equations: 8, svgs: 1, honest: 8, refsBlocks: 1, densePerTab: 2,
    note: '5 grouped top tabs, 8 deep leaf sections, a real architecture SVG, exact algorithm steps and constants',
  },
  experiments: {
    minTopTabs: 5, maxTopTabs: 6, minLeafTabs: 8, equations: 6, svgs: 1, honest: 1, refsBlocks: 1, densePerTab: 2,
    note: '5 grouped top tabs, 8 deep leaf sections, prose never reduced to info-box cards, exact metric equations',
  },
  benchmark: {
    minTopTabs: 5, maxTopTabs: 6, minLeafTabs: 15, equations: 2, svgs: 1, honest: 1, refsBlocks: 1, densePerTab: 0,
    note: 'numbers ONLY from a committed artifact; honest degradation curve; per-row provenance',
  },
};

const browser = await chromium.launch();
const page = await (await browser.newContext({ viewport: { width: 1600, height: 1000 } })).newPage();
let failures = 0;
const totals = { dense: 0, equations: 0, svgs: 0, honest: 0, refs: 0 };

for (const [route, floor] of Object.entries(FLOORS)) {
  await page.goto(`${BASE}/${route}`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(1800);

  /** Tabs are traversed, because content inside an unopened tab still has to exist. */
  /* The doc pages use the shell's SubTabs (.subtablist); the App uses Tabs (.tablist).
     An earlier revision of this gate looked only for .tablist and reported "tabs 0/6" on
     pages that have eight. That is a false failure, and it is exactly the kind of unchecked
     measurement this file exists to prevent. Both are counted now. */
  /* Scoped to the FIRST tab strip on the page and re-resolved on every iteration. Clicking a
     top-level tab swaps the nested SubTabs underneath it, so a count taken once and indexed
     blindly walks off the end: the previous revision timed out on .nth(6) after the set shrank. */
  const strip = page.locator('.tablist, .subtablist').first();
  const tabCount = await strip.locator('button').count();
  const perTab = [];
  let leafCount = 0;
  const measureVisibleLeaf = () => page.evaluate((minWords) => {
    const top = document.querySelector('.tabpanel:not([hidden])');
    const scope = top?.querySelector('.subtabpanel:not([hidden])')
      || top
      || document.querySelector('.subtabpanel:not([hidden])')
      || document.querySelector('.page-body');
    const paras = [...scope.querySelectorAll('p')]
      .filter((p) => p.innerText.split(/\s+/).filter(Boolean).length >= minWords);
    return {
      dense: paras.length,
      equations: scope.querySelectorAll('.equation, .katex-display').length,
      captioned: [...scope.querySelectorAll('.equation')].filter((e) => e.innerText.trim().length > 40).length,
      svgs: scope.querySelectorAll('svg').length,
      honest: scope.querySelectorAll('.callout-honest').length,
      refs: scope.querySelectorAll('.th-refs').length,
      longestPara: Math.max(0, ...[...scope.querySelectorAll('p')]
        .map((el) => el.innerText.split(/\s+/).filter(Boolean).length)),
    };
  }, DENSE_WORDS);
  for (let i = 0; i < Math.max(tabCount, 1); i += 1) {
    if (tabCount > 0) {
      const buttons = strip.locator('button');
      if (i >= await buttons.count()) break;
      await buttons.nth(i).click({ timeout: 8000 }).catch(() => {});
      await page.waitForTimeout(180);
    }
    const top = page.locator('.tabpanel:not([hidden])').first();
    const nested = top.locator('.subtablist:visible').first();
    const nestedCount = await nested.locator('button').count();
    if (nestedCount > 0) {
      leafCount += nestedCount;
      for (let j = 0; j < nestedCount; j += 1) {
        await nested.locator('button').nth(j).click({ timeout: 8000 });
        await page.waitForTimeout(120);
        perTab.push(await measureVisibleLeaf());
      }
    } else {
      leafCount += 1;
      perTab.push(await measureVisibleLeaf());
    }
  }

  const sum = (k) => perTab.reduce((a, t) => a + t[k], 0);
  const m = {
    tabs: tabCount,
    leafTabs: leafCount,
    dense: sum('dense'),
    equations: sum('equations'),
    captioned: sum('captioned'),
    svgs: sum('svgs'),
    honest: sum('honest'),
    refs: sum('refs'),
    minDenseInAnyTab: perTab.length ? Math.min(...perTab.map((t) => t.dense)) : 0,
    longestPara: Math.max(0, ...perTab.map((t) => t.longestPara || 0)),
  };
  totals.dense += m.dense; totals.equations += m.equations; totals.svgs += m.svgs;
  totals.honest += m.honest; totals.refs += m.refs;

  const short = [];
  if (floor.minTopTabs && m.tabs < floor.minTopTabs) short.push(`top tabs ${m.tabs}/${floor.minTopTabs}`);
  if (floor.maxTopTabs && m.tabs > floor.maxTopTabs) short.push(`top tabs ${m.tabs}/${floor.maxTopTabs} maximum`);
  if (floor.minLeafTabs && m.leafTabs < floor.minLeafTabs) short.push(`leaf sections ${m.leafTabs}/${floor.minLeafTabs}`);
  if (floor.equations && m.equations < floor.equations) short.push(`equations ${m.equations}/${floor.equations}`);
  // `captioned` was computed and never asserted, so the floor documented as ">=N CAPTIONED
  // equations" was really enforced against the raw equation count. A page could meet it with bare
  // formulas carrying no explanation, which is the thing the floor exists to prevent.
  if (floor.equations && m.captioned < Math.min(3, floor.equations)) {
    short.push(`captioned equations ${m.captioned}/${Math.min(3, floor.equations)} (an equation with no explaining text does not count)`);
  }
  if (floor.svgs && m.svgs < floor.svgs) short.push(`svgs ${m.svgs}/${floor.svgs}`);
  if (floor.honest && m.honest < floor.honest) short.push(`honest callouts ${m.honest}/${floor.honest}`);
  if (floor.refsBlocks && m.refs < floor.refsBlocks) short.push(`Refs blocks ${m.refs}/${floor.refsBlocks}`);
  if (floor.densePerTab && m.minDenseInAnyTab < floor.densePerTab) {
    short.push(`thinnest tab has ${m.minDenseInAnyTab} dense paragraphs, floor is ${floor.densePerTab} ("a two-line tab is an automatic FAIL")`);
  }
  if (floor.sections && m.dense < floor.sections) short.push(`deep sections ${m.dense}/${floor.sections}`);
  /* The ADR asks for "a rigorous, hundreds-of-words explanation". A page whose LONGEST
     paragraph is caption-length has no dense prose at all, whatever its section count says. */
  if (m.longestPara < 90) short.push(`longest paragraph ${m.longestPara} words (no dense prose on the page)`);

  if (short.length) {
    failures += 1;
    console.log(`${route.padEnd(15)} FAIL  ${short.join(' · ')}`);
    console.log(`${''.padEnd(15)}       ADR floor: ${floor.note}`);
  } else {
    console.log(`${route.padEnd(15)} PASS  ${JSON.stringify(m)}`);
  }
}

await browser.close();
console.log(`\ntotals across the five doc pages: ${totals.dense} dense paragraphs · ${totals.equations} equations · ${totals.svgs} svgs · ${totals.honest} honest callouts · ${totals.refs} Refs blocks`);
console.log('ADR-0017 reference totals (RotorVitals): ~82 dense paragraphs · 34 equations · ~10 svgs · 14 honest callouts · 24 references');
console.log(failures
  ? `\nCONTENT DEPTH GATE FAILED on ${failures} of ${Object.keys(FLOORS).length} pages`
  : '\nCONTENT DEPTH GATE PASSED: every page meets its ADR-0017 section 2 floor.');
process.exit(failures ? 1 : 0);
