import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react'

// ── Small charts for an agent's exams over time ──────────────────────
//
// Plain SVG, sized to their box. Colours come from the .fd-viz slots in
// index.css (validated for colour-blind separation on both themes' surfaces):
// a series keeps its slot whatever else is shown. Lines get a crosshair and
// one tooltip listing every series at that exam; bars get a tooltip each;
// both can be stepped through with the arrow keys. Every chart has a table
// view (ChartTable) — the light theme's lighter slots need it.

export interface Series {
  key: string
  label: string
  color: string
  /** Its value at each x it has one (smoothed, when *raw* is given). */
  points: { x: number; y: number }[]
  /** The values before smoothing: drawn faint, and what the tooltip says. */
  raw?: { x: number; y: number }[]
}

function niceTicks(min: number, max: number, count = 4): number[] {
  const span = max - min || 1
  const raw = span / count
  const mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw
  const out: number[] = []
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) out.push(Number(v.toFixed(6)))
  return out
}

/** The box's width, kept current. */
function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => setWidth(el.clientWidth))
    ro.observe(el)
    setWidth(el.clientWidth)
    return () => ro.disconnect()
  }, [])
  return [ref, width]
}

function Tooltip({ left, width, children }: { left: number; width: number; children: ReactNode }) {
  const flip = left > width * 0.6
  return (
    <div role="status" aria-live="polite"
      className="pointer-events-none absolute top-1 z-10 min-w-[9rem] max-w-[16rem] rounded-lg border border-zinc-700 bg-zinc-950/95 px-2.5 py-2 text-xs shadow-xl"
      style={flip ? { right: Math.max(0, width - left + 10) } : { left: left + 10 }}>
      {children}
    </div>
  )
}

/** A short stroke of a series' colour: how a tooltip or a legend keys a line. */
export function LineKey({ color }: { color: string }) {
  return <span aria-hidden className="inline-block h-0.5 w-3 shrink-0 rounded-full" style={{ background: color }} />
}

export function LineChart({ series, xCount, xLabel, xTick, yMin = 0, yMax, yFormat, height = 200, ariaLabel, endLabels = false }: {
  series: Series[]
  /** x runs 0 … xCount-1. */
  xCount: number
  /** What the tooltip calls an x, and what the axis does. */
  xLabel: (x: number) => ReactNode
  xTick: (x: number) => string
  yMin?: number
  /** The top of the axis (default: the highest value, rounded up). */
  yMax?: number
  yFormat: (v: number) => string
  height?: number
  ariaLabel: string
  /** Each line's last value beside its end (for two lines at most; dropped where they'd collide). */
  endLabels?: boolean
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const [at, setAt] = useState<number | null>(null)
  const clip = `fd-clip-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`
  const all = series.flatMap((s) => [...s.points, ...(s.raw ?? [])])
  const top = yMax ?? Math.max(yMin + 1e-6, ...all.map((p) => p.y)) * 1.08
  const ticks = niceTicks(yMin, top, 4)
  const hi = Math.max(top, ticks[ticks.length - 1] ?? top)
  const pl = 40
  const pr = endLabels ? 52 : 14
  const pt = 10
  const pb = 24
  const w = Math.max(0, width - pl - pr)
  const h = height - pt - pb
  const sx = (x: number) => pl + (xCount > 1 ? (x / (xCount - 1)) * w : w / 2)
  const sy = (y: number) => pt + h - ((y - yMin) / (hi - yMin || 1)) * h
  const path = (pts: { x: number; y: number }[]) =>
    pts.map((p, n) => `${n ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join('')
  const step = Math.max(1, Math.ceil(xCount / Math.max(2, Math.floor(w / 56))))
  const xTicks = Array.from({ length: xCount }, (_, x) => x).filter((x) => x % step === 0 || x === xCount - 1)
    .filter((x, n, a) => n === a.length - 1 || a[n + 1] - x >= step * 0.6)
  const dots = xCount <= 40
  const valueAt = (s: Series, x: number) => (s.raw ?? s.points).find((p) => p.x === x)?.y
  const pick = (clientX: number) => {
    const r = box.current?.getBoundingClientRect()
    if (!r || xCount < 1) return
    const x = xCount > 1 ? Math.round(((clientX - r.left - pl) / (w || 1)) * (xCount - 1)) : 0
    setAt(Math.max(0, Math.min(xCount - 1, x)))
  }
  // End labels: each line's last value; the second dropped when it would sit on the first.
  const ends = endLabels ? series.slice(0, 2).map((s) => {
    const last = s.points[s.points.length - 1]
    return last ? { key: s.key, y: sy(last.y), text: yFormat(last.y), x: sx(last.x) } : null
  }).filter((e): e is NonNullable<typeof e> => e !== null) : []
  if (ends.length === 2 && Math.abs(ends[0].y - ends[1].y) < 13) ends.pop()

  return (
    <div ref={box} className="relative select-none" style={{ height }}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={ariaLabel} className="block overflow-visible">
          <defs><clipPath id={clip}><rect x={pl - 6} y={0} width={w + 12} height={height} /></clipPath></defs>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={pl} x2={pl + w} y1={sy(t)} y2={sy(t)} stroke="var(--viz-grid)" strokeWidth={1} />
              <text x={pl - 8} y={sy(t)} dy="0.32em" textAnchor="end" className="tabular-nums" fontSize={10} fill="var(--viz-ink-soft)">{yFormat(t)}</text>
            </g>
          ))}
          <line x1={pl} x2={pl + w} y1={sy(yMin)} y2={sy(yMin)} stroke="var(--viz-axis)" strokeWidth={1} />
          {xTicks.map((x) => (
            <text key={x} x={sx(x)} y={height - 6} textAnchor="middle" className="tabular-nums" fontSize={10} fill="var(--viz-ink-soft)">{xTick(x)}</text>
          ))}
          <g clipPath={`url(#${clip})`}>
            {series.map((s) => s.raw && s.raw.length > 1 && (
              <path key={`${s.key}-raw`} d={path(s.raw)} fill="none" stroke={s.color} strokeWidth={1.5} strokeOpacity={0.28}
                strokeLinejoin="round" strokeLinecap="round" />
            ))}
            {series.map((s) => s.points.length > 1 && (
              <path key={s.key} d={path(s.points)} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
            ))}
            {series.map((s) => (dots || s.points.length === 1) && s.points.map((p) => (
              <circle key={`${s.key}-${p.x}`} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={s.color} stroke="var(--viz-surface)" strokeWidth={2} />
            )))}
          </g>
          {at !== null && (
            <g pointerEvents="none">
              <line x1={sx(at)} x2={sx(at)} y1={pt} y2={pt + h} stroke="var(--viz-axis)" strokeWidth={1} />
              {series.map((s) => {
                const p = s.points.find((q) => q.x === at)
                return p && <circle key={s.key} cx={sx(at)} cy={sy(p.y)} r={5} fill={s.color} stroke="var(--viz-surface)" strokeWidth={2} />
              })}
            </g>
          )}
          {ends.map((e) => (
            <text key={e.key} x={e.x + 8} y={e.y} dy="0.32em" fontSize={11} fontWeight={600} className="tabular-nums" fill="var(--viz-ink)">{e.text}</text>
          ))}
          <rect x={pl - 6} y={0} width={w + 12} height={height} fill="transparent" tabIndex={0}
            aria-label={`${ariaLabel}: use the arrow keys to step through the exams`}
            className="cursor-crosshair outline-none focus-visible:stroke-violet-500"
            onPointerMove={(e) => pick(e.clientX)} onPointerDown={(e) => pick(e.clientX)} onPointerLeave={() => setAt(null)}
            onFocus={() => setAt((a) => a ?? xCount - 1)} onBlur={() => setAt(null)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
                e.preventDefault()
                setAt((a) => Math.max(0, Math.min(xCount - 1, (a ?? xCount - 1) + (e.key === 'ArrowLeft' ? -1 : 1))))
              }
            }} />
        </svg>
      )}
      {at !== null && width > 0 && (
        <Tooltip left={sx(at)} width={width}>
          <div className="mb-1.5 text-[11px] text-zinc-400">{xLabel(at)}</div>
          <ul className="flex flex-col gap-1">
            {series.map((s) => {
              const v = valueAt(s, at)
              return v !== undefined && (
                <li key={s.key} className="flex items-center gap-2">
                  <LineKey color={s.color} />
                  <span className="font-semibold tabular-nums text-zinc-100">{yFormat(v)}</span>
                  <span className="truncate text-zinc-400">{s.label}</span>
                </li>
              )
            })}
          </ul>
        </Tooltip>
      )}
    </div>
  )
}

export interface StackColumn {
  x: number
  parts: { key: string; label: string; color: string; value: number }[]
}

/** Columns of parts stacked from one baseline (a 2px gap between parts, the top part rounded). */
export function StackedBars({ columns, xCount, xLabel, xTick, yMax, yFormat, height = 160, ariaLabel, unit }: {
  columns: StackColumn[]
  xCount: number
  xLabel: (x: number) => ReactNode
  xTick: (x: number) => string
  yMax: number
  yFormat: (v: number) => string
  height?: number
  ariaLabel: string
  /** What a part's value counts, in its tooltip ("answers"). */
  unit: (value: number) => string
}) {
  const [box, width] = useWidth<HTMLDivElement>()
  const [at, setAt] = useState<number | null>(null)
  const pl = 40
  const pr = 14
  const pt = 8
  const pb = 24
  const w = Math.max(0, width - pl - pr)
  const h = height - pt - pb
  const slot = w / Math.max(1, xCount)
  const bar = Math.max(3, Math.min(24, slot * 0.62))
  const cx = (x: number) => pl + slot * (x + 0.5)
  const sy = (v: number) => (v / (yMax || 1)) * h
  const ticks = niceTicks(0, yMax, 4)
  const step = Math.max(1, Math.ceil(xCount / Math.max(2, Math.floor(w / 56))))
  const byX = new Map(columns.map((c) => [c.x, c]))
  const shown = at !== null ? byX.get(at) : undefined
  return (
    <div ref={box} className="relative select-none" style={{ height }}>
      {width > 0 && (
        <svg width={width} height={height} role="img" aria-label={ariaLabel} className="block overflow-visible"
          onPointerLeave={() => setAt(null)}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={pl} x2={pl + w} y1={pt + h - sy(t)} y2={pt + h - sy(t)} stroke="var(--viz-grid)" strokeWidth={1} />
              <text x={pl - 8} y={pt + h - sy(t)} dy="0.32em" textAnchor="end" fontSize={10} className="tabular-nums" fill="var(--viz-ink-soft)">{yFormat(t)}</text>
            </g>
          ))}
          {columns.map((c) => {
            let base = pt + h
            const parts = c.parts.filter((p) => p.value > 0)
            return (
              <g key={c.x} opacity={at === null || at === c.x ? 1 : 0.55}>
                {parts.map((p, n) => {
                  const full = sy(p.value)
                  const hgt = Math.max(1, full - (n < parts.length - 1 ? 2 : 0))
                  const y = base - hgt
                  base -= full
                  const x = cx(c.x) - bar / 2
                  const r = n === parts.length - 1 ? Math.min(4, hgt, bar / 2) : 0
                  const d = `M${x},${y + hgt}V${y + r}Q${x},${y} ${x + r},${y}H${x + bar - r}Q${x + bar},${y} ${x + bar},${y + r}V${y + hgt}Z`
                  return <path key={p.key} d={d} fill={p.color} />
                })}
              </g>
            )
          })}
          <line x1={pl} x2={pl + w} y1={pt + h} y2={pt + h} stroke="var(--viz-axis)" strokeWidth={1} />
          {Array.from({ length: xCount }, (_, x) => x).filter((x) => x % step === 0 || x === xCount - 1).map((x) => (
            <text key={x} x={cx(x)} y={height - 6} textAnchor="middle" fontSize={10} className="tabular-nums" fill="var(--viz-ink-soft)">{xTick(x)}</text>
          ))}
          {Array.from({ length: xCount }, (_, x) => (
            <rect key={x} x={pl + slot * x} y={0} width={slot} height={pt + h} fill="transparent" tabIndex={0}
              aria-label={`${ariaLabel}, ${xTick(x)}`} className="outline-none focus-visible:fill-zinc-500/10"
              onPointerEnter={() => setAt(x)} onFocus={() => setAt(x)} onBlur={() => setAt(null)} />
          ))}
        </svg>
      )}
      {shown && width > 0 && at !== null && (
        <Tooltip left={cx(at)} width={width}>
          <div className="mb-1.5 text-[11px] text-zinc-400">{xLabel(at)}</div>
          <ul className="flex flex-col gap-1">
            {shown.parts.map((p) => (
              <li key={p.key} className="flex items-center gap-2">
                <span aria-hidden className="h-2 w-2 shrink-0 rounded-sm" style={{ background: p.color }} />
                <span className="font-semibold tabular-nums text-zinc-100">{unit(p.value)}</span>
                <span className="truncate text-zinc-400">{p.label}</span>
              </li>
            ))}
          </ul>
        </Tooltip>
      )}
    </div>
  )
}

/** A legend whose entries switch their series on and off (one always stays on). */
export function Legend({ items, hidden, onToggle, mark = 'line' }: {
  items: { key: string; label: string; color: string; note?: string }[]
  hidden: Set<string>
  onToggle?: (key: string) => void
  mark?: 'line' | 'box'
}) {
  return (
    <ul className="flex flex-wrap gap-1.5" aria-label="Legend">
      {items.map((it) => {
        const off = hidden.has(it.key)
        const key = mark === 'line' ? <LineKey color={it.color} />
          : <span aria-hidden className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: it.color }} />
        return (
          <li key={it.key}>
            {onToggle ? (
              <button onClick={() => onToggle(it.key)} aria-pressed={!off}
                className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition-colors ${off
                  ? 'border-zinc-800 text-zinc-600' : 'border-zinc-700 text-zinc-300 hover:bg-zinc-800'}`}>
                <span className={off ? 'opacity-30' : ''}>{key}</span>{it.label}
                {it.note && <span className="tabular-nums text-zinc-500">{it.note}</span>}
              </button>
            ) : (
              <span className="flex items-center gap-1.5 px-1 py-1 text-xs text-zinc-400">{key}{it.label}</span>
            )}
          </li>
        )
      })}
    </ul>
  )
}

/** A chart's numbers as a table: a row an x, a column a series. */
export function ChartTable({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  return (
    <div className="max-h-72 overflow-auto rounded-xl border border-zinc-800">
      <table className="w-full text-left text-xs">
        <thead className="sticky top-0 bg-zinc-900 text-zinc-500">
          <tr>{head.map((h) => <th key={h} className="whitespace-nowrap px-3 py-2 font-medium">{h}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-zinc-800 text-zinc-300">
          {rows.map((r, n) => (
            <tr key={n}>{r.map((c, i) => <td key={i} className={`whitespace-nowrap px-3 py-1.5 ${i ? 'tabular-nums' : ''}`}>{c}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** A small trend line: the de-emphasis grey, its latest value in the accent. */
export function Sparkline({ values, width = 76, height = 22, max = 100 }: { values: number[]; width?: number; height?: number; max?: number }) {
  const pts = useMemo(() => values.map((v, n) => [
    values.length > 1 ? 2 + (n / (values.length - 1)) * (width - 4) : width / 2,
    2 + (1 - Math.max(0, Math.min(max, v)) / (max || 1)) * (height - 4),
  ]), [values, width, height, max])
  if (!values.length) return <span className="inline-block" style={{ width, height }} />
  const last = pts[pts.length - 1]
  return (
    <svg width={width} height={height} aria-hidden className="shrink-0 overflow-visible">
      {pts.length > 1 && (
        <polyline points={pts.map((p) => p.join(',')).join(' ')} fill="none" className="stroke-zinc-500"
          strokeWidth={1.5} strokeLinejoin="round" strokeLinecap="round" />
      )}
      <circle cx={last[0]} cy={last[1]} r={2.5} fill="var(--viz-1)" />
    </svg>
  )
}
