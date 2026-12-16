import { useEffect, useMemo, useRef, useState } from 'react';
import { useShellLang } from '@fasl-work/caos-app-shell';
import { displayNumber } from '../lib/numberFormat';

/** One categorical bar. `ci` draws a low/high whisker; `mark` is a short badge appended to the label and drawn
 *  at the bar end; `sub` is a secondary right-aligned readout. Mirrors the shared RotorVitals/DispatchLab bar. */
export interface BarDatum {
  key: string;
  label: string;
  value: number;
  color?: string;
  ci?: [number, number];
  mark?: string;
  sub?: string;
}

/** Interactive horizontal bar chart (React + SVG, the interactive-viz rubric's prescribed lib for categorical
 *  bars): hover/focus value-readout, a Fit vs From-0 baseline toggle, theme-aware via CSS vars, keyboard-operable
 *  and a screen-reader data table. Marks are drawn + labelled, never colour-only. */
export function BarChart({
  data, unit = '', valueFmt, height, ariaLabel, defaultBaseline = 'fit', highlightKey, note,
}: {
  data: BarDatum[];
  unit?: string;
  valueFmt?: (v: number) => string;
  height?: number;
  ariaLabel: string;
  defaultBaseline?: 'fit' | 'zero';
  highlightKey?: string;
  note?: string;
}) {
  const es = useShellLang() === 'es';
  const fmtValue = valueFmt ?? ((value: number) => displayNumber(value, 1, es));
  const hostRef = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(600);
  const [baseline, setBaseline] = useState<'fit' | 'zero'>(defaultBaseline);
  const [active, setActive] = useState<number | null>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth || 600));
    ro.observe(el);
    setW(el.clientWidth || 600);
    return () => ro.disconnect();
  }, []);

  const rowH = 30;
  const padT = 6;
  const padB = 26;
  const labelW = Math.min(190, Math.max(96, Math.round(w * 0.32)));
  const rightW = 62;
  const plotX = labelW + 6;
  const plotW = Math.max(40, w - plotX - rightW);
  const svgH = height ?? padT + data.length * rowH + padB;

  const { d0, d1, ticks } = useMemo(() => {
    if (!data.length) return { d0: 0, d1: 1, ticks: [0, 1] };
    let lo = Infinity, hi = -Infinity;
    for (const b of data) {
      const vs = [b.value, ...(b.ci ?? [])].filter((x) => Number.isFinite(x));
      for (const v of vs) { if (v < lo) lo = v; if (v > hi) hi = v; }
    }
    if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
    if (baseline === 'zero') lo = Math.min(0, lo);
    const span = hi - lo || Math.abs(hi) || 1;
    let a = baseline === 'zero' ? Math.min(0, lo) : lo - span * 0.08;
    let b = hi + span * 0.06;
    if (a === b) b = a + 1;
    const step = niceStep((b - a) / 4);
    a = baseline === 'zero' ? Math.min(0, lo) : Math.floor(a / step) * step;
    b = Math.ceil(b / step) * step;
    const tk: number[] = [];
    for (let t = a; t <= b + step * 0.5; t += step) tk.push(Math.round(t * 1e6) / 1e6);
    return { d0: a, d1: b, ticks: tk };
  }, [data, baseline]);

  const xOf = (v: number) => plotX + ((v - d0) / (d1 - d0 || 1)) * plotW;
  const clampedActive = active != null && active >= 0 && active < data.length ? active : null;
  const broken = baseline === 'fit' && d0 > 0;

  return (
    <div ref={hostRef} style={{ width: '100%', position: 'relative' }}>
      <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', marginBottom: '0.25rem', flexWrap: 'wrap' }}>
        <div className="fs-seg" role="group" aria-label="axis baseline">
          <button type="button" className={`fs-chip${baseline === 'fit' ? ' fs-on' : ''}`} onClick={() => setBaseline('fit')} aria-pressed={baseline === 'fit'}>Fit</button>
          <button type="button" className={`fs-chip${baseline === 'zero' ? ' fs-on' : ''}`} onClick={() => setBaseline('zero')} aria-pressed={baseline === 'zero'}>From 0</button>
        </div>
        {broken && <span className="fs-hint fs-small" style={{ opacity: 0.8 }}>axis starts at {fmtValue(d0)}{unit ? ` ${unit}` : ''}</span>}
        {clampedActive != null && (
          <span className="fs-hint fs-small fs-mono" style={{ marginLeft: 'auto' }}>
            {data[clampedActive].label}: <b>{fmtValue(data[clampedActive].value)}{unit ? ` ${unit}` : ''}</b>
            {data[clampedActive].ci && <> ({fmtValue(data[clampedActive].ci![0])}-{fmtValue(data[clampedActive].ci![1])})</>}
          </span>
        )}
      </div>

      <svg
        width={w} height={svgH} viewBox={`0 0 ${w} ${svgH}`} role="img" aria-label={ariaLabel}
        style={{ display: 'block', font: '11px ui-monospace, monospace', touchAction: 'none' }}
        onMouseLeave={() => setActive(null)}
      >
        {ticks.map((t, i) => {
          const x = xOf(t);
          if (x < plotX - 0.5 || x > plotX + plotW + 0.5) return null;
          return (
            <g key={`t${i}`}>
              <line x1={x} y1={padT} x2={x} y2={svgH - padB} stroke="var(--color-border)" strokeWidth={0.5} opacity={0.6} />
              <text x={x} y={svgH - padB + 14} textAnchor="middle" fill="var(--color-fg-faint)">{abbrev(t, es)}</text>
            </g>
          );
        })}

        {data.map((b, i) => {
          const y = padT + i * rowH;
          const cy = y + rowH / 2;
          const isActive = i === clampedActive;
          const isHi = b.key === highlightKey;
          const col = b.color || 'var(--color-accent)';
          const bx = xOf(b.value);
          const barLeft = xOf(Math.max(d0, Math.min(b.value, d0)));
          return (
            <g
              key={b.key}
              tabIndex={0}
              role="button"
              aria-label={`${b.label}: ${fmtValue(b.value)}${unit ? ` ${unit}` : ''}${b.mark ? `, ${b.mark}` : ''}`}
              onMouseEnter={() => setActive(i)}
              onFocus={() => setActive(i)}
              onBlur={() => setActive(null)}
              onKeyDown={(e) => {
                if (e.key === 'ArrowDown') { e.preventDefault(); (e.currentTarget.nextElementSibling as SVGGElement | null)?.focus?.(); }
                if (e.key === 'ArrowUp') { e.preventDefault(); (e.currentTarget.previousElementSibling as SVGGElement | null)?.focus?.(); }
              }}
              style={{ outline: 'none', cursor: 'default' }}
            >
              {(isActive || isHi) && <rect x={0} y={y} width={w} height={rowH} fill="var(--color-fg)" opacity={isActive ? 0.06 : 0.03} />}
              <text x={labelW} y={cy + 3} textAnchor="end" fill="var(--color-fg)">
                {truncate(b.label, 26)}{b.mark ? ` ${b.mark}` : ''}
              </text>
              <rect x={Math.min(barLeft, bx)} y={y + 6} width={Math.max(1, Math.abs(bx - barLeft))} height={rowH - 12} rx={2} fill={col} opacity={isActive ? 1 : isHi ? 0.95 : 0.82} />
              {b.ci && (
                <g stroke="var(--color-fg)" strokeWidth={1} opacity={0.55}>
                  <line x1={xOf(b.ci[0])} y1={cy} x2={xOf(b.ci[1])} y2={cy} />
                  <line x1={xOf(b.ci[0])} y1={cy - 4} x2={xOf(b.ci[0])} y2={cy + 4} />
                  <line x1={xOf(b.ci[1])} y1={cy - 4} x2={xOf(b.ci[1])} y2={cy + 4} />
                </g>
              )}
              <text x={Math.min(w - 2, bx + 5)} y={cy + 3} textAnchor="start" fill="var(--color-fg)" fontWeight={isActive ? 700 : 400}>
                {abbrev(b.value, es)}{b.sub ? ` ${b.sub}` : ''}
              </text>
            </g>
          );
        })}
      </svg>

      {note && <p className="fs-hint fs-small" style={{ marginTop: '0.2rem' }}>{note}</p>}

      <table style={srOnly}>
        <caption>{ariaLabel}</caption>
        <thead><tr><th>Category</th><th>Value{unit ? ` (${unit})` : ''}</th></tr></thead>
        <tbody>{data.map((b) => <tr key={b.key}><th scope="row">{b.label}{b.mark ? ` ${b.mark}` : ''}</th><td>{fmtValue(b.value)}</td></tr>)}</tbody>
      </table>
    </div>
  );
}

const srOnly: React.CSSProperties = { position: 'absolute', width: 1, height: 1, padding: 0, margin: -1, overflow: 'hidden', clip: 'rect(0 0 0 0)', whiteSpace: 'nowrap', border: 0 };

function niceStep(raw: number): number {
  if (!(raw > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const n = raw / p;
  const s = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
  return s * p;
}

function abbrev(v: number, es: boolean): string {
  if (!Number.isFinite(v)) return '--';
  const a = Math.abs(v);
  if (a >= 1e6) return displayNumber(v / 1e6, a >= 1e7 ? 0 : 1, es) + 'M';
  if (a >= 1e3) return displayNumber(v / 1e3, a >= 1e4 ? 0 : 1, es) + 'k';
  if (a >= 10) return displayNumber(v, 0, es);
  if (a >= 1) return displayNumber(v, 1, es);
  return displayNumber(v, 2, es);
}

function truncate(s: string, n: number): string {
  return s.length > n ? s.slice(0, n - 1) + '…' : s;
}
