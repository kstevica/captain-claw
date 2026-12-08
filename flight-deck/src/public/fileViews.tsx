// The file viewer's text files (files.tsx shows pictures, audio and video):
// Markdown formatted, with its tables; CSV and TSV as a table; an HTML page
// as a page, in a frame that runs nothing (fileFormats.ts); anything else,
// and the source of those, as it is.

import { useMemo } from 'react'
import type { Viewer } from './fileActions'
import { framedHtml, numeric, parseSheet, sniffSeparator, SHEET_ROWS } from './fileFormats'
import { PublicMarkdown } from './Markdown'
import { useStore } from './store'

const PANEL = 'pub-scroll min-h-0 w-full flex-1 overflow-auto rounded-2xl shadow-2xl'

function Source({ text }: { text: string }) {
  return (
    <pre className={`${PANEL} whitespace-pre-wrap break-words bg-white p-5 font-mono text-[13px] leading-relaxed text-stone-800`}>
      {text}
    </pre>
  )
}

function MarkdownPage({ text }: { text: string }) {
  return (
    <div className={`${PANEL} bg-pub-surface p-5 text-pub-ink sm:p-8`}>
      <PublicMarkdown text={text} />
    </div>
  )
}

function HtmlPage({ text, name }: { text: string; name: string }) {
  const page = useMemo(() => framedHtml(text), [text])
  // A creator the deck doesn't trust: a link the page opens stays sandboxed.
  const trusted = useStore((s) => s.page?.trusted !== false)
  return (
    // No allow-scripts and no allow-same-origin: the page can't run anything
    // or reach this one. Links to the web open in a tab of their own.
    <iframe title={name} srcDoc={page} sandbox={trusted ? 'allow-popups allow-popups-to-escape-sandbox' : 'allow-popups'}
      referrerPolicy="no-referrer" className={`${PANEL} border-0 bg-white`} />
  )
}

function SheetTable({ text, tsv, cut }: { text: string; tsv: boolean; cut: boolean }) {
  const sheet = useMemo(() => parseSheet(text, tsv ? '\t' : sniffSeparator(text), cut), [text, tsv, cut])
  const cols = Array.from({ length: sheet.width }, (_, i) => i)
  if (!sheet.width) {
    return <p className="w-full rounded-2xl bg-pub-surface px-5 py-4 text-sm text-pub-soft shadow-2xl">Nothing in this file.</p>
  }
  return (
    <div className={`${PANEL} bg-pub-surface`}>
      <table className="w-full border-separate border-spacing-0 text-left text-[13px]">
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c} scope="col"
                className="sticky top-0 z-[1] whitespace-nowrap border-b border-pub-line bg-pub-raised px-4 py-2.5 text-[12px] font-semibold text-pub-ink">
                {sheet.header[c] ?? ''}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sheet.rows.map((r, i) => (
            <tr key={i} className="hover:bg-pub-hover">
              {cols.map((c) => {
                const cell = r[c] ?? ''
                // As written (line breaks too); a long value wraps in a readable column.
                const fit = cell.length <= 28 ? 'whitespace-pre' : 'min-w-[14rem] max-w-[24rem] whitespace-pre-wrap'
                return (
                  <td key={c} className={`${fit} border-b border-pub-line px-4 py-2 align-top text-pub-ink ${numeric(cell) ? 'text-right tabular-nums' : ''}`}>
                    <span className="break-words">{cell}</span>
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="px-4 py-3 text-xs text-pub-faint">
        {sheet.total.toLocaleString()} {sheet.total === 1 ? 'row' : 'rows'}
        {sheet.total > SHEET_ROWS && ` · showing the first ${SHEET_ROWS.toLocaleString()}`}
      </p>
    </div>
  )
}

const WIDTH: Record<string, string> = { markdown: 'max-w-3xl', html: 'max-w-5xl', csv: 'max-w-6xl', text: 'max-w-4xl' }

export function TextFile({ viewer }: { viewer: Viewer }) {
  const { kind, text, raw, cut, name } = viewer
  let body
  if (raw || kind === 'text') body = <Source text={text} />
  else if (kind === 'markdown') body = <MarkdownPage text={text} />
  else if (kind === 'html') body = <HtmlPage text={text} name={name} />
  else body = <SheetTable text={text} tsv={/\.tsv$/i.test(viewer.rel)} cut={cut} />
  return (
    <div className={`flex h-full w-full flex-col gap-2 ${WIDTH[kind] || 'max-w-4xl'}`}>
      {body}
      {cut && (
        <p className="shrink-0 text-center text-xs text-white/70">
          This is the start of a long file. Download it for all of it.
        </p>
      )}
    </div>
  )
}
