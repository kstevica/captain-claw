// The table viewer: one of the visitor's own tables, its rows a page at a
// time, and an export. A sheet over the chat (full screen on a phone).

import { useEffect, useRef } from 'react'
import { Download, Table2, X } from 'lucide-react'
import {
  cellText, closeTable, downloadTable, moreRows, tableTitle, useTableView,
} from './tableActions'
import { Spinner } from './ui'

export function TableViewer() {
  const view = useTableView((s) => s.view)
  const panel = useRef<HTMLDivElement | null>(null)
  const open = !!view

  useEffect(() => {
    if (!open) return
    const prev = document.activeElement as HTMLElement | null
    panel.current?.focus()
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeTable() } }
    window.addEventListener('keydown', onKey, true)
    return () => { window.removeEventListener('keydown', onKey, true); prev?.focus?.() }
  }, [open])

  if (!view) return null
  const title = tableTitle(view.name)
  const first = view.loading && !view.rows.length
  return (
    <div className="pub-fade fixed inset-0 z-50 flex items-stretch justify-center bg-black/40 backdrop-blur-[2px] sm:items-center sm:p-6"
      role="dialog" aria-modal="true" aria-label={title}
      onClick={(e) => { if (e.target === e.currentTarget) closeTable() }}>
      <div ref={panel} tabIndex={-1}
        className="pub-rise flex w-full max-w-5xl flex-col overflow-hidden bg-pub-surface shadow-2xl outline-none sm:max-h-[85vh] sm:rounded-[28px]">
        <div className="flex items-center gap-3 border-b border-pub-line px-4 pt-[max(.75rem,env(safe-area-inset-top))] pb-3 sm:px-5 sm:pt-4">
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-pub-accent-soft text-pub-accent-text">
            <Table2 size={17} aria-hidden="true" />
          </span>
          <div className="min-w-0 flex-1">
            <div className="truncate text-[15px] font-semibold text-pub-ink" title={view.name}>{title}</div>
            <div className="text-xs text-pub-faint">
              {first ? 'Loading…' : <>
                {view.total.toLocaleString()} {view.total === 1 ? 'row' : 'rows'}
                <span className="hidden sm:inline"> · kept by the agent for you</span>
              </>}
            </div>
          </div>
          {!view.error && (
            <div className="flex items-center gap-1">
              <button type="button" onClick={() => void downloadTable(view.name, 'csv')}
                className="inline-flex h-9 items-center gap-1.5 rounded-full px-3 text-[13px] font-medium text-pub-soft hover:bg-pub-hover hover:text-pub-ink"
                aria-label={`Download ${title} as CSV`}>
                <Download size={15} aria-hidden="true" /> CSV
              </button>
              <button type="button" onClick={() => void downloadTable(view.name, 'xlsx')}
                className="hidden h-9 items-center gap-1.5 rounded-full px-3 text-[13px] font-medium text-pub-soft hover:bg-pub-hover hover:text-pub-ink sm:inline-flex"
                aria-label={`Download ${title} as Excel`}>
                <Download size={15} aria-hidden="true" /> Excel
              </button>
            </div>
          )}
          <button type="button" onClick={closeTable} className="pub-icon-btn text-pub-soft hover:bg-pub-hover hover:text-pub-ink" aria-label="Close">
            <X size={20} />
          </button>
        </div>

        <div className="pub-scroll min-h-0 flex-1 overflow-auto">
          {first && (
            <div className="space-y-2 p-5">{[0, 1, 2, 3].map((i) => <div key={i} className="pub-skeleton h-9" />)}</div>
          )}
          {view.error && (
            <p className="m-5 rounded-2xl bg-pub-raised px-4 py-3 text-[13px] text-pub-soft">{view.error}</p>
          )}
          {!first && !view.error && view.rows.length === 0 && (
            <p className="m-5 rounded-2xl bg-pub-raised px-4 py-3 text-[13px] text-pub-soft">
              Nothing in this table yet. Ask the agent to add something.
            </p>
          )}
          {view.rows.length > 0 && (
            <table className="w-full border-separate border-spacing-0 text-left text-[13px]">
              <thead>
                <tr>
                  <th scope="col" className="sticky top-0 z-[1] w-14 border-b border-pub-line bg-pub-surface px-4 py-2.5 text-right text-[11px] font-semibold uppercase tracking-[0.06em] text-pub-faint">#</th>
                  {view.columns.map((c) => (
                    <th key={c} scope="col" className="sticky top-0 z-[1] whitespace-nowrap border-b border-pub-line bg-pub-surface px-4 py-2.5 text-[11px] font-semibold uppercase tracking-[0.06em] text-pub-faint">
                      {c.replace(/_+/g, ' ')}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {view.rows.map((r, i) => (
                  <tr key={String(r._id ?? i)} className="hover:bg-pub-hover">
                    <td className="whitespace-nowrap border-b border-pub-line px-4 py-2.5 text-right align-top tabular-nums text-pub-faint"
                      title={r._mine === false ? 'Added by the agent’s owner' : undefined}>
                      {i + 1}{r._mine === false && <span className="ml-1 inline-block h-1.5 w-1.5 rounded-full bg-pub-faint align-middle" aria-label="Added by the agent’s owner" />}
                    </td>
                    {view.columns.map((c) => {
                      const text = cellText(r[c])
                      // Short values (dates, names, amounts) stay on one line;
                      // long ones wrap in a readable column.
                      const fit = text.length <= 28 ? 'whitespace-nowrap' : 'min-w-[14rem] max-w-[22rem]'
                      return (
                        <td key={c} className={`${fit} border-b border-pub-line px-4 py-2.5 align-top ${typeof r[c] === 'number' ? 'text-right tabular-nums' : ''} ${text ? 'text-pub-ink' : 'text-pub-faint'}`}>
                          <span className="line-clamp-3 break-words" title={text.length > 80 ? text : undefined}>{text || '—'}</span>
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {!view.error && view.rows.length > 0 && view.rows.length < view.total && (
            <div className="flex justify-center p-4">
              <button type="button" onClick={() => void moreRows()} disabled={view.loading}
                className="inline-flex h-10 items-center gap-2 rounded-full bg-pub-raised px-5 text-[13px] font-semibold text-pub-ink hover:bg-pub-hover disabled:opacity-60">
                {view.loading ? <Spinner size={14} /> : null}
                Show more ({(view.total - view.rows.length).toLocaleString()} left)
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
