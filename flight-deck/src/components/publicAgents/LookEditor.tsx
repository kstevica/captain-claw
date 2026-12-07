// The public page's look: its name, tagline, welcome, starter prompts, colour
// and theme, in cards. The draft lives in the panel (switching sections keeps
// it); the phone beside it shows every keystroke, and turns to the screen the
// owner is editing (the arrival for the tagline, the chat for the welcome and
// the starters).

import { useLayoutEffect, useRef, type KeyboardEvent, type ReactNode } from 'react'
import {
  Bold, Check, Italic, Link2, List, ListOrdered, MessageSquareText, Palette, Plus, Sparkles, Type, X,
} from 'lucide-react'
import type { PageInfo, PageTheme } from '../../services/publicAgents'
import { inputCls } from '../console/parts'

export interface LookDraft {
  title: string
  tagline: string
  welcome: string
  starters: string[]
  accent: string
  theme: PageTheme
}

/** The part of the page being edited: the phone shows its screen. */
export type LookPart = 'arrival' | 'chat'

const SWATCHES = ['#7c5cff', '#4f46e5', '#2563eb', '#0284c7', '#0d9488', '#059669',
  '#65a30d', '#d97706', '#ea580c', '#e11d48', '#db2777', '#475569']

const THEMES: { value: PageTheme; label: string; hint: string }[] = [
  { value: 'auto', label: 'Auto', hint: 'Follows each visitor’s device' },
  { value: 'light', label: 'Light', hint: 'Always light' },
  { value: 'dark', label: 'Dark', hint: 'Always dark' },
]

const HEX = /^#[0-9a-f]{6}$/i

function Card({ icon: Icon, title, hint, aside, children }: {
  icon: typeof Type
  title: string
  hint: string
  aside?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="rounded-2xl border border-zinc-800 bg-zinc-950 p-5 shadow-sm">
      <div className="mb-4 flex items-start gap-3">
        <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-violet-500/10 text-violet-600 dark:text-violet-400">
          <Icon className="h-4 w-4" />
        </span>
        <div className="min-w-0 flex-1">
          <h3 className="text-sm font-semibold text-zinc-100">{title}</h3>
          <p className="mt-0.5 text-xs leading-relaxed text-zinc-500">{hint}</p>
        </div>
        {aside}
      </div>
      {children}
    </section>
  )
}

function Counter({ value, max }: { value: string; max: number }) {
  if (value.length < max * 0.8) return null
  return (
    <span className={`text-[11px] tabular-nums ${value.length >= max ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
      {value.length}/{max}
    </span>
  )
}

function Field({ id, label, value, max, children }: { id: string; label: string; value: string; max: number; children: ReactNode }) {
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="text-xs font-medium text-zinc-300">{label}</label>
        <Counter value={value} max={max} />
      </div>
      {children}
    </div>
  )
}

// ── The welcome: a roomy editor with a formatting bar ──

interface Edit { text: string; start: number; end: number }
type Change = (text: string, start: number, end: number) => Edit

/** **text**: wraps the selection, or takes the marks off it again. */
const wrap = (mark: string, filler: string): Change => (text, start, end) => {
  const sel = text.slice(start, end)
  const before = text.slice(0, start)
  const after = text.slice(end)
  if (before.endsWith(mark) && after.startsWith(mark)) {
    return { text: before.slice(0, -mark.length) + sel + after.slice(mark.length), start: start - mark.length, end: end - mark.length }
  }
  const inner = sel || filler
  return { text: before + mark + inner + mark + after, start: start + mark.length, end: start + mark.length + inner.length }
}

/** A list: each selected line starts with "- " (or 1., 2.), or no longer does. */
const list = (numbered: boolean): Change => (text, start, end) => {
  const from = text.lastIndexOf('\n', start - 1) + 1
  const nl = text.indexOf('\n', end)
  const to = nl === -1 ? text.length : nl
  const lines = text.slice(from, to).split('\n')
  const marked = numbered ? /^\d+\.\s/ : /^[-*]\s/
  const off = lines.every((l) => marked.test(l))
  const next = lines.map((l, i) => (off ? l.replace(marked, '') : `${numbered ? `${i + 1}.` : '-'} ${l.replace(/^([-*]|\d+\.)\s/, '')}`)).join('\n')
  return { text: text.slice(0, from) + next + text.slice(to), start: from, end: from + next.length }
}

/** [text](https://…): the address selected, to type over. */
const link: Change = (text, start, end) => {
  const sel = text.slice(start, end) || 'link text'
  const url = 'https://'
  const gap = start === end && start > 0 && !/\s/.test(text[start - 1]) ? ' ' : ''
  const out = `${gap}[${sel}](${url})`
  const at = start + gap.length + sel.length + 3
  return { text: text.slice(0, start) + out + text.slice(end), start: at, end: at + url.length }
}

const TOOLS: { icon: typeof Bold; label: string; keys?: string; change: Change }[] = [
  { icon: Bold, label: 'Bold', keys: 'b', change: wrap('**', 'bold text') },
  { icon: Italic, label: 'Italic', keys: 'i', change: wrap('*', 'italic text') },
  { icon: List, label: 'Bulleted list', change: list(false) },
  { icon: ListOrdered, label: 'Numbered list', change: list(true) },
  { icon: Link2, label: 'Link', keys: 'k', change: link },
]

const MAC = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)

function WelcomeEditor({ value, max, onChange, onFocus }: {
  value: string
  max: number
  onChange: (v: string) => void
  onFocus: () => void
}) {
  const box = useRef<HTMLTextAreaElement | null>(null)

  // The box grows with the text, so the whole welcome is in view.
  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 176), 560)}px`
  }, [value])

  const apply = (change: Change) => {
    const el = box.current
    if (!el) return
    const out = change(value, el.selectionStart, el.selectionEnd)
    if (out.text.length > max) return
    onChange(out.text)
    requestAnimationFrame(() => { el.focus(); el.setSelectionRange(out.start, out.end) })
  }

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!(e.metaKey || e.ctrlKey) || e.altKey || e.shiftKey) return
    const tool = TOOLS.find((t) => t.keys === e.key.toLowerCase())
    if (tool) {
      e.preventDefault()
      apply(tool.change)
    }
  }

  const near = value.length >= max * 0.9
  return (
    <div className="overflow-hidden rounded-xl border border-zinc-700 bg-zinc-950 transition-shadow focus-within:border-violet-500/60 focus-within:ring-2 focus-within:ring-violet-500/15">
      <div role="toolbar" aria-label="Formatting" className="flex items-center gap-0.5 border-b border-zinc-800 bg-zinc-900/60 px-1.5 py-1">
        {TOOLS.map((t, i) => (
          <span key={t.label} className="contents">
            {i === 2 || i === 4 ? <span className="mx-1 h-4 w-px bg-zinc-800" aria-hidden="true" /> : null}
            <button type="button" onMouseDown={(e) => e.preventDefault()} onClick={() => apply(t.change)}
              aria-label={t.label} title={t.keys ? `${t.label} (${MAC ? '⌘' : 'Ctrl+'}${t.keys.toUpperCase()})` : t.label}
              className="rounded-md p-1.5 text-zinc-500 transition-colors hover:bg-zinc-800 hover:text-zinc-100">
              <t.icon className="h-3.5 w-3.5" />
            </button>
          </span>
        ))}
        <span className={`ml-auto pr-1.5 text-[11px] tabular-nums ${value.length >= max ? 'text-amber-600 dark:text-amber-400' : near ? 'text-zinc-400' : 'text-zinc-500'}`}>
          {value.length.toLocaleString()} / {max.toLocaleString()}
        </span>
      </div>
      <textarea ref={box} id="pub-welcome" value={value} maxLength={max} onFocus={onFocus} onKeyDown={onKey}
        onChange={(e) => onChange(e.target.value)} spellCheck
        placeholder={'Say who it is and what it can help with.\n\nA blank line starts a new paragraph.'}
        className="block w-full resize-none bg-transparent px-4 py-3 text-[14px] leading-relaxed text-zinc-100 placeholder-zinc-600 focus:outline-none" />
      <div className="border-t border-zinc-800 px-4 py-2 text-[11px] leading-relaxed text-zinc-500">
        <span className="font-medium text-zinc-400">**bold**</span> · <span className="italic text-zinc-400">*italic*</span> · lines starting with “-” make a list · a blank line, a new paragraph
      </div>
    </div>
  )
}

// ── The theme, as a small picture of the page ──

function ThemeSketch({ theme, accent }: { theme: PageTheme; accent: string }) {
  const half = (dark: boolean) => (
    <div className={`flex h-full flex-1 flex-col items-center justify-center gap-1 ${dark ? 'bg-zinc-800' : 'bg-white'}`}>
      <span className="h-3 w-3 rounded-[5px]" style={{ background: accent }} />
      <span className={`h-1 w-8 rounded-full ${dark ? 'bg-zinc-500' : 'bg-zinc-300'}`} />
      <span className={`h-1 w-5 rounded-full ${dark ? 'bg-zinc-600' : 'bg-zinc-200'}`} />
    </div>
  )
  return (
    <div className="flex h-14 overflow-hidden rounded-lg ring-1 ring-black/10" aria-hidden="true">
      {theme === 'dark' ? half(true) : theme === 'light' ? half(false) : <>{half(false)}{half(true)}</>}
    </div>
  )
}

export function LookEditor({ draft, onChange, onPart, info, agentName }: {
  draft: LookDraft
  onChange: (patch: Partial<LookDraft>) => void
  /** The owner started editing a part the phone should show. */
  onPart?: (part: LookPart) => void
  info: PageInfo
  agentName: string
}) {
  const lim = info.limits
  const accent = HEX.test(draft.accent) ? draft.accent.toLowerCase() : info.defaults.accent
  const setStarter = (i: number, v: string) => onChange({ starters: draft.starters.map((s, j) => (j === i ? v : s)) })
  const dropStarter = (i: number) => onChange({ starters: draft.starters.filter((_, j) => j !== i) })
  const toChat = () => onPart?.('chat')

  return (
    <div className="space-y-4">
      <Card icon={Type} title="Name and tagline" hint="The top of the page, where a visitor arrives.">
        <div className="space-y-4">
          <Field id="pub-title" label="Name on the page" value={draft.title} max={lim.title}>
            <input id="pub-title" className={inputCls} value={draft.title} maxLength={lim.title}
              placeholder={agentName} onChange={(e) => onChange({ title: e.target.value })} />
          </Field>
          <Field id="pub-tagline" label="Tagline" value={draft.tagline} max={lim.tagline}>
            <input id="pub-tagline" className={inputCls} value={draft.tagline} maxLength={lim.tagline}
              placeholder="What it helps with, in a line" onFocus={() => onPart?.('arrival')}
              onChange={(e) => onChange({ tagline: e.target.value })} />
          </Field>
        </div>
      </Card>

      <Card icon={MessageSquareText} title="Welcome message"
        hint="Shown at the top of every new chat, under “How can I help?” — what it is, what to ask, what it won’t do.">
        <WelcomeEditor value={draft.welcome} max={lim.welcome} onFocus={toChat} onChange={(welcome) => onChange({ welcome })} />
      </Card>

      <Card icon={Sparkles} title="Starter prompts" hint="Buttons under the welcome: a visitor taps one to start."
        aside={<span className="shrink-0 rounded-full bg-zinc-900 px-2 py-0.5 text-[11px] tabular-nums text-zinc-500 ring-1 ring-zinc-800">{draft.starters.length} of {lim.starters}</span>}>
        <ol className="space-y-2">
          {draft.starters.map((s, i) => (
            <li key={i} className="group flex items-center gap-2">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-zinc-900 text-[11px] font-semibold tabular-nums text-zinc-500 ring-1 ring-zinc-800">
                {i + 1}
              </span>
              <input className={inputCls} value={s} maxLength={lim.starter} aria-label={`Starter prompt ${i + 1}`}
                placeholder="A question a visitor might start with" onFocus={toChat} onChange={(e) => setStarter(i, e.target.value)} />
              <button type="button" onClick={() => dropStarter(i)} aria-label={`Remove starter prompt ${i + 1}`} title="Remove"
                className="shrink-0 rounded-lg p-2 text-zinc-500 transition-colors hover:bg-red-500/10 hover:text-red-600 dark:hover:text-red-400">
                <X className="h-4 w-4" />
              </button>
            </li>
          ))}
        </ol>
        {draft.starters.length < lim.starters && (
          <button type="button" onClick={() => { onChange({ starters: [...draft.starters, ''] }); toChat() }}
            className={`flex w-full items-center justify-center gap-1.5 rounded-xl border border-dashed border-zinc-700 py-2.5 text-xs font-medium text-zinc-400 transition-colors hover:border-violet-500/50 hover:bg-violet-500/5 hover:text-violet-700 dark:hover:text-violet-300 ${draft.starters.length ? 'mt-3' : ''}`}>
            <Plus className="h-3.5 w-3.5" /> Add a starter prompt
          </button>
        )}
      </Card>

      <Card icon={Palette} title="Colour and theme" hint="The page’s buttons and highlights, light or dark.">
        <div className="text-xs font-medium text-zinc-300">Colour</div>
        <div className="mt-2 flex flex-wrap items-center gap-2" role="radiogroup" aria-label="Colour">
          {SWATCHES.map((c) => {
            const on = accent === c
            return (
              <button key={c} type="button" role="radio" aria-checked={on} aria-label={c} title={c}
                onClick={() => onChange({ accent: c })}
                className={`flex h-8 w-8 items-center justify-center rounded-full transition-transform hover:scale-110 ${on ? 'ring-2 ring-zinc-100 ring-offset-2 ring-offset-zinc-950' : ''}`}
                style={{ background: c }}>
                {on && <Check className="h-4 w-4 text-white" />}
              </button>
            )
          })}
          <label className="relative flex h-8 items-center gap-1.5 rounded-full border border-zinc-700 pl-1 pr-3 text-xs text-zinc-400 hover:border-zinc-500"
            title="Your own colour">
            <span className="h-6 w-6 rounded-full" style={{ background: accent }} aria-hidden="true" />
            <span className="font-mono">{accent}</span>
            <input type="color" value={accent} onChange={(e) => onChange({ accent: e.target.value.toLowerCase() })}
              aria-label="Pick your own colour" className="absolute inset-0 cursor-pointer opacity-0" />
          </label>
        </div>

        <div className="mt-5 text-xs font-medium text-zinc-300">Theme</div>
        <div role="radiogroup" aria-label="Theme" className="mt-2 grid grid-cols-3 gap-2.5">
          {THEMES.map((t) => {
            const on = draft.theme === t.value
            return (
              <button key={t.value} type="button" role="radio" aria-checked={on} onClick={() => onChange({ theme: t.value })}
                className={`rounded-xl border p-2 text-left transition-colors ${on
                  ? 'border-violet-500/70 bg-violet-500/5 ring-2 ring-violet-500/15' : 'border-zinc-800 hover:border-zinc-600'}`}>
                <ThemeSketch theme={t.value} accent={accent} />
                <span className="mt-2 flex items-center gap-1.5 px-0.5">
                  <span className={`text-sm font-medium ${on ? 'text-violet-700 dark:text-violet-200' : 'text-zinc-200'}`}>{t.label}</span>
                  {on && <Check className="h-3.5 w-3.5 text-violet-600 dark:text-violet-300" />}
                </span>
                <span className="block px-0.5 text-[11px] leading-snug text-zinc-500">{t.hint}</span>
              </button>
            )
          })}
        </div>
      </Card>

      {info.disclaimer && (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 px-3.5 py-2.5 text-xs leading-relaxed text-zinc-400">
          <span className="font-medium text-zinc-300">Shown with every chat</span> (from the agent’s archetype):{' '}
          {info.disclaimer}
        </div>
      )}
    </div>
  )
}
