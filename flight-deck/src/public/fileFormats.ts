// What the file viewer (fileViews.tsx) makes of a text file: a CSV or TSV
// as rows, an HTML page as a document that can't run anything.

// ── CSV and TSV ──

export const SHEET_ROWS = 1000

export interface Sheet {
  header: string[]
  rows: string[][] // at most SHEET_ROWS
  total: number // rows in the file (after the header)
  width: number
}

/** A .csv's separator, from its first line (outside quotes): a comma, or a
 *  semicolon or a tab when there are more of those. */
export function sniffSeparator(text: string): string {
  const counts: Record<string, number> = { ',': 0, ';': 0, '\t': 0 }
  let quoted = false
  for (let i = 0; i < text.length && i < 20_000; i++) {
    const ch = text[i]
    if (ch === '"') quoted = !quoted
    else if (!quoted && (ch === '\n' || ch === '\r')) break
    else if (!quoted && ch in counts) counts[ch] += 1
  }
  let best = ','
  for (const sep of [';', '\t']) if (counts[sep] > counts[best]) best = sep
  return best
}

/** RFC 4180: a field in quotes may hold the separator, line breaks and ""
 *  for a quote. A byte-order mark, \r\n or \n; blank lines are skipped.
 *  *cut*: the text stops part-way through the file, so its last row may be
 *  partial and is left out. */
export function parseSheet(text: string, sep: string, cut = false): Sheet {
  const kept: string[][] = []
  let total = 0
  let width = 0
  let row: string[] = []
  let field = ''
  let quoted = false

  const endRow = () => {
    row.push(field)
    field = ''
    if (row.length > 1 || row[0] !== '') {
      total += 1
      if (kept.length <= SHEET_ROWS) {
        kept.push(row)
        width = Math.max(width, row.length)
      }
    }
    row = []
  }

  const n = text.length
  let start = text.charCodeAt(0) === 0xfeff ? 1 : 0 // a byte-order mark
  for (let i = start; i < n; i++) {
    const ch = text[i]
    if (quoted) {
      if (ch !== '"') continue
      if (text[i + 1] === '"') {
        field += text.slice(start, i + 1)
        start = i + 2
        i += 1
      } else {
        field += text.slice(start, i)
        start = i + 1
        quoted = false
      }
      continue
    }
    if (ch === '"' && field === '' && start === i) {
      quoted = true
      start = i + 1
    } else if (ch === sep) {
      field += text.slice(start, i)
      row.push(field)
      field = ''
      start = i + 1
    } else if (ch === '\n' || ch === '\r') {
      field += text.slice(start, i)
      endRow()
      if (ch === '\r' && text[i + 1] === '\n') i += 1
      start = i + 1
    }
    // Anything else (after a closing quote too) stays in the field as it is.
  }
  field += text.slice(start, n)
  if (field !== '' || row.length) endRow()

  if (cut && total > 0) {
    if (kept.length === total) kept.pop() // the last row was kept
    total -= 1
  }
  const [header = [], ...rows] = kept
  return { header, rows: rows.slice(0, SHEET_ROWS), total: Math.max(0, total - 1), width }
}

/** A number as people write one (1,234.5 · -3 · 12 % · 1 234,5): right-aligned. */
export function numeric(cell: string): boolean {
  return cell.length < 24 && /^[-+(]?[\d\s.,']*\d[\d\s.,']*\)?\s*%?$/.test(cell.trim())
}

// ── HTML ──

const INERT = 'script, iframe, frame, frameset, object, embed, applet, portal, base, meta[http-equiv]'

/** A page to show in a sandboxed frame (no scripts, no same origin). Anything
 *  that loads or runs something else is taken out; a link to the web opens in
 *  a new tab without a referrer, an in-page link (#…) scrolls, and any other
 *  link (a relative path, javascript:) is plain text. The deck page's own
 *  rules still hold in the frame: nothing from other sites loads. */
export function framedHtml(source: string): string {
  const doc = new DOMParser().parseFromString(source, 'text/html')
  doc.querySelectorAll(INERT).forEach((el) => el.remove())
  doc.querySelectorAll('a[href], area[href]').forEach((a) => {
    const href = (a.getAttribute('href') || '').trim()
    if (href.startsWith('#')) return
    if (/^(https?:|mailto:)/i.test(href)) {
      a.setAttribute('target', '_blank')
      a.setAttribute('rel', 'noopener noreferrer')
    } else {
      a.removeAttribute('href')
    }
  })
  doc.querySelectorAll('form').forEach((f) => f.removeAttribute('action'))
  const meta = doc.createElement('meta')
  meta.setAttribute('name', 'referrer')
  meta.setAttribute('content', 'no-referrer')
  doc.head.prepend(meta)
  return (doc.doctype ? '<!DOCTYPE html>\n' : '') + doc.documentElement.outerHTML
}
