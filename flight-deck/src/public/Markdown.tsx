// Markdown for the public page: react-markdown + remark-gfm, rendered as
// React text (skipHtml, never raw HTML). Math (KaTeX) is loaded only when a
// reply has some. Links open in a new tab with no referrer; a link to one of
// the visitor's files (#file:…) is a file chip; a picture from the web is a
// link, never loaded (no tracking pixels — the page's CSP blocks them anyway).

import { memo, useEffect, useState, type ReactNode } from 'react'
import Markdown, { type Components, type Options } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Check, Copy, ImageIcon } from 'lucide-react'
import { hasMath, relFromHref } from './text'
import { FileChip } from './files'

type Plugins = { remark: Options['remarkPlugins']; rehype: Options['rehypePlugins'] }

const BASE_REMARK: Options['remarkPlugins'] = [remarkGfm]
let mathPlugins: Plugins | null = null
let mathLoading: Promise<Plugins> | null = null

function loadMath(): Promise<Plugins> {
  if (!mathLoading) {
    mathLoading = import('./math').then((m) => {
      mathPlugins = { remark: [remarkGfm, m.remarkMath], rehype: [m.rehypeKatex] }
      return mathPlugins
    })
  }
  return mathLoading
}

function useMath(needed: boolean): Plugins | null {
  const [plugins, setPlugins] = useState<Plugins | null>(needed ? mathPlugins : null)
  useEffect(() => {
    if (!needed || plugins) return
    let live = true
    loadMath().then((p) => { if (live) setPlugins(p) }).catch(() => { /* plain text then */ })
    return () => { live = false }
  }, [needed, plugins])
  return needed ? plugins : null
}

function textOf(node: ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(textOf).join('')
  if (node && typeof node === 'object' && 'props' in node) {
    return textOf((node as { props: { children?: ReactNode } }).props.children)
  }
  return ''
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const [copied, setCopied] = useState(false)
  const copy = () => {
    void navigator.clipboard?.writeText(textOf(children).replace(/\n$/, '')).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1400)
    })
  }
  return (
    <div className="pub-code group">
      <button type="button" onClick={copy} className="pub-code-copy" aria-label="Copy code">
        {copied ? <Check size={14} /> : <Copy size={14} />}
        <span>{copied ? 'Copied' : 'Copy'}</span>
      </button>
      <pre>{children}</pre>
    </div>
  )
}

const COMPONENTS: Components = {
  a: ({ href, children }) => {
    const rel = href ? relFromHref(href) : null
    if (rel) return <FileChip rel={rel} label={textOf(children)} />
    if (!href || !/^(https?:|mailto:)/i.test(href)) return <span>{children}</span>
    return <a href={href} target="_blank" rel="noopener noreferrer nofollow">{children}</a>
  },
  img: ({ src, alt }) => {
    const url = typeof src === 'string' ? src : ''
    const label = alt?.trim() || 'picture'
    if (/^https?:/i.test(url)) {
      return (
        <a className="pub-md-img" href={url} target="_blank" rel="noopener noreferrer nofollow">
          <ImageIcon size={14} /> {label}
        </a>
      )
    }
    return <span className="pub-md-img"><ImageIcon size={14} /> {label}</span>
  },
  pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
  table: ({ children }) => <div className="pub-table"><table>{children}</table></div>,
  input: ({ type, checked }) =>
    type === 'checkbox' ? <span className="pub-check" aria-hidden="true">{checked ? '☑' : '☐'}</span> : null,
}

function MarkdownView({ text, className }: { text: string; className?: string }) {
  const math = useMath(hasMath(text))
  return (
    <div className={`pub-md${className ? ' ' + className : ''}`}>
      <Markdown
        remarkPlugins={math ? math.remark : BASE_REMARK}
        rehypePlugins={math ? math.rehype : undefined}
        components={COMPONENTS}
        skipHtml
      >
        {text}
      </Markdown>
    </div>
  )
}

export const PublicMarkdown = memo(MarkdownView)
