import { formatNumber } from '@fasl-work/caos-app-shell';

/** Product-wide display formatter. The shell owns language, separators and absent values. */
export function displayNumber(
  value: number | null | undefined,
  decimals: number,
  es: boolean,
  absent = '--',
): string {
  if (value == null || !Number.isFinite(value)) return absent;
  return formatNumber(value, es ? 'es' : 'en', { decimals, grouping: false });
}
/** SVG path data is a machine grammar and therefore always uses an ASCII decimal point. */
export function svgNumber(value: number, decimals = 1): string {
  return formatNumber(value, 'en', { decimals, grouping: false });
}
