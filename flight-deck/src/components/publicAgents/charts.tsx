// The Public console's small charts, drawn with plain elements: one series
// each (violet, checked against both themes' card surface), columns at most
// 24px wide with a 4px rounded top and a 2px gap, hairline gridlines, a
// tooltip on hover and keyboard focus, and a table view of the same rows.

import { useState, type ReactNode } from 'react'
import { BarChart3, Table2 } from 'lucide-react'

export interface Column {
  key: string
  /** Under the column (only some are shown) and in the tooltip and table. */
  label: string
  value: number
  /** A second line in the tooltip, and a column in the table. */
  detail?: string
}

/** The top of the axis: a clean number at or above the highest value, whose half is whole. */
function axisTop(max: number): number {
  if (max <= 1) return 1
  const p = 10 ** Math.floor(Math.log10(max))
  for (const m of [1, 2, 4, 6, 8, 10]) if (m * p >= max) return m * p
  return 10 * p
}

/** A card with a title and a switch between the chart and a table of its rows. */
export function ChartCard({ title, hint, table, children, className = '' }: {
  title: string
  hint?: ReactNode
  table: { head: string[]; rows: (string | number)[][] }
  children: ReactNode
  className?: string
}) {
  const [asTable, setAsTable] = useState(false)
  return (
    <section className={`rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4 sm:p-5 ${className}`}>
      <div className="mb-3 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-zinc-100">{title}</h3>
          {hint && <p className="mt-0.5 text-xs text-zinc-500">{hint}</p>}
        </div>
        <button type="button" onClick={() => setAsTable((v) => !v)} aria-pressed={asTable}
          title={asTable ? 'Show the chart' : 'Show as a table'} aria-label={asTable ? 'Show the chart' : 'Show as a table'}
          className="shrink-0 rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
          {asTable ? <BarChart3 className="h-3.5 w-3.5" /> : <Table2 className="h-3.5 w-3.5" />}
        </button>
      </div>
      {asTable ? (
        <div className="max-h-64 overflow-y-auto rounded-xl border border-zinc-800">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-zinc-900 text-zinc-500">
              <tr>{table.head.map((h, i) => <th key={h} className={`px-3 py-1.5 font-medium ${i ? 'text-right' : ''}`}>{h}</th>)}</tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70">
              {table.rows.map((r, i) => (
                <tr key={i} className="text-zinc-300">
                  {r.map((v, j) => <td key={j} className={`px-3 py-1.5 ${j ? 'text-right tabular-nums' : ''}`}>{v}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : children}
    </section>
  )
}

/** Columns over a shared baseline (one per day, or per hour). ``labelled``:
 *  the indexes whose label is written under the axis. */
export function ColumnChart({ data, labelled, unit, height = 132 }: {
  data: Column[]
  labelled: number[]
  unit: [string, string]
  height?: number
}) {
  const [hover, setHover] = useState(-1)
  const max = Math.max(0, ...data.map((d) => d.value))
  const top = axisTop(max)
  const ticks = top === 1 ? [0, 1] : [0, top / 2, top]
  const n = data.length
  const at = (i: number) => `calc(${((i + 0.5) / n) * 100}%)`
  const say = (v: number) => `${v.toLocaleString()} ${v === 1 ? unit[0] : unit[1]}`
  const tip = hover >= 0 ? data[hover] : null

  return (
    <div className="relative select-none">
      <div className="flex" style={{ height }}>
        <div className="relative w-8 shrink-0" aria-hidden="true">
          {ticks.map((t) => (
            <span key={t} className="absolute right-2 translate-y-1/2 text-[10px] leading-none tabular-nums text-zinc-500"
              style={{ bottom: `${(t / top) * 100}%` }}>{t.toLocaleString()}</span>
          ))}
        </div>
        <div className="relative min-w-0 flex-1">
          {ticks.map((t) => (
            <div key={t} aria-hidden="true" className="absolute inset-x-0 border-t border-zinc-800"
              style={{ bottom: `${(t / top) * 100}%` }} />
          ))}
          <div className="absolute inset-0 flex items-end gap-[2px]" role="list">
            {data.map((d, i) => (
              <div key={d.key} role="listitem" tabIndex={0} aria-label={`${d.label}: ${say(d.value)}${d.detail ? `, ${d.detail}` : ''}`}
                onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(-1)}
                onFocus={() => setHover(i)} onBlur={() => setHover(-1)}
                className="flex h-full min-w-0 flex-1 items-end justify-center rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-violet-500/40">
                {d.value > 0 && (
                  <div className={`w-full max-w-[24px] rounded-t-[4px] transition-colors ${hover === i ? 'bg-violet-400' : 'bg-violet-500'}`}
                    style={{ height: `max(2px, ${(d.value / top) * 100}%)` }} />
                )}
              </div>
            ))}
          </div>
          {tip && (
            <div role="tooltip" className="pointer-events-none absolute -top-2 z-10 whitespace-nowrap rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 shadow-lg"
              style={{ left: at(hover), transform: `translate(${hover < n / 6 ? '-10%' : hover > (5 * n) / 6 ? '-90%' : '-50%'}, -100%)` }}>
              <div className="text-xs font-semibold text-zinc-100">{say(tip.value)}</div>
              <div className="text-[11px] text-zinc-500">{tip.label}{tip.detail ? ` · ${tip.detail}` : ''}</div>
            </div>
          )}
        </div>
      </div>
      <div className="relative ml-8 mt-1.5 h-3.5" aria-hidden="true">
        {labelled.filter((i) => i >= 0 && i < n).map((i) => (
          <span key={i} className="absolute whitespace-nowrap text-[10px] leading-none text-zinc-500"
            style={{ left: at(i), transform: `translateX(${i === 0 && n > 1 ? '-25%' : i === n - 1 && n > 1 ? '-75%' : '-50%'})` }}>
            {data[i].label}
          </span>
        ))}
      </div>
    </div>
  )
}

export interface Ranked {
  key: string
  label: ReactNode
  /** What the bar measures. */
  value: number
  /** Beside the value: the row's number in words. */
  text: string
  sub?: ReactNode
  title?: string
  onClick?: () => void
}

/** A ranked list with a thin bar under each name; the number at its end. */
export function RankedBars({ rows, empty }: { rows: Ranked[]; empty: string }) {
  if (!rows.length) return <p className="py-6 text-center text-xs text-zinc-500">{empty}</p>
  const max = Math.max(1, ...rows.map((r) => r.value))
  return (
    <ul className="space-y-2.5">
      {rows.map((r) => {
        const body = (
          <>
            <div className="flex items-baseline justify-between gap-3">
              <span className="min-w-0 truncate text-xs text-zinc-200">{r.label}</span>
              <span className="shrink-0 text-[11px] tabular-nums text-zinc-400">{r.text}</span>
            </div>
            {r.sub && <div className="truncate text-[11px] text-zinc-500">{r.sub}</div>}
            <div className="mt-1 h-2">
              <div className="h-2 rounded-r-[4px] bg-violet-500" style={{ width: `max(2px, ${(r.value / max) * 100}%)` }} />
            </div>
          </>
        )
        return (
          <li key={r.key} title={r.title}>
            {r.onClick ? (
              <button type="button" onClick={r.onClick}
                className="-mx-2 block w-[calc(100%+1rem)] rounded-lg px-2 py-1 text-left hover:bg-zinc-800/50">{body}</button>
            ) : body}
          </li>
        )
      })}
    </ul>
  )
}
