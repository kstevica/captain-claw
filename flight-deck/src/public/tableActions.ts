// The visitor's own tables in the agent's datastore: which one is open in
// the viewer (tables.tsx), its rows a page at a time, and exporting one.
// Read-only here: the agent makes and changes tables in the chat.

import { create } from 'zustand'
import { exportTable, tableRows, type ApiError, type ExportFormat, type TableRows } from './api'
import { flash, freshToken } from './store'

export const PAGE_ROWS = 50

export interface TableView {
  name: string
  rows: TableRows['rows']
  columns: string[]
  total: number
  loading: boolean
  error: string
}

export const useTableView = create<{ view: TableView | null }>(() => ({ view: null }))

function message(e: unknown): string {
  const err = e as ApiError
  return err?.status === 404 ? 'That table isn’t there any more.' : err?.message || 'Couldn’t open that table.'
}

/** Its columns as the visitor reads them: the row number (``_id``) apart. */
function columnsOf(page: TableRows): string[] {
  const named = (page.columns || []).filter((c) => c !== '_id')
  if (named.length) return named
  const first = page.rows[0]
  return first ? Object.keys(first).filter((k) => k !== '_id' && k !== '_mine') : []
}

export async function openTable(name: string): Promise<void> {
  useTableView.setState({ view: { name, rows: [], columns: [], total: 0, loading: true, error: '' } })
  try {
    const page = await tableRows(await freshToken(), name, 0, PAGE_ROWS)
    if (useTableView.getState().view?.name !== name) return
    useTableView.setState({ view: {
      name, rows: page.rows, columns: columnsOf(page), total: Number(page.total) || page.rows.length,
      loading: false, error: '',
    } })
  } catch (e) {
    if (useTableView.getState().view?.name !== name) return
    useTableView.setState({ view: { name, rows: [], columns: [], total: 0, loading: false, error: message(e) } })
  }
}

export async function moreRows(): Promise<void> {
  const v = useTableView.getState().view
  if (!v || v.loading || v.rows.length >= v.total) return
  useTableView.setState({ view: { ...v, loading: true } })
  try {
    const page = await tableRows(await freshToken(), v.name, v.rows.length, PAGE_ROWS)
    const now = useTableView.getState().view
    if (now?.name !== v.name) return
    useTableView.setState({ view: {
      ...now, rows: [...now.rows, ...page.rows], total: Number(page.total) || now.total, loading: false,
    } })
  } catch (e) {
    const now = useTableView.getState().view
    if (now?.name === v.name) useTableView.setState({ view: { ...now, loading: false } })
    flash(message(e))
  }
}

export function closeTable(): void {
  useTableView.setState({ view: null })
}

export async function downloadTable(name: string, format: ExportFormat): Promise<void> {
  try {
    const blob = await exportTable(await freshToken(), name, format)
    const url = URL.createObjectURL(new Blob([blob], { type: 'application/octet-stream' }))
    const a = document.createElement('a')
    a.href = url
    a.download = `${name}.${format}`
    a.rel = 'noopener'
    document.body.appendChild(a)
    a.click()
    a.remove()
    setTimeout(() => URL.revokeObjectURL(url), 30_000)
  } catch (e) {
    flash(message(e))
  }
}

/** "client_receipts" → "Client receipts". */
export function tableTitle(name: string): string {
  const words = name.replace(/_+/g, ' ').trim()
  return words ? words[0].toUpperCase() + words.slice(1) : name
}

/** A cell as text: empty for nothing, numbers in the visitor's locale. */
export function cellText(value: unknown): string {
  if (value === null || value === undefined || value === '') return ''
  if (typeof value === 'number') return Number.isFinite(value) ? value.toLocaleString() : String(value)
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  if (typeof value === 'object') {
    try { return JSON.stringify(value) } catch { return String(value) }
  }
  return String(value)
}
