// The public page's look: its name, tagline, welcome, starter prompts, colour
// and theme. The draft lives in the panel (switching tabs keeps it); the
// preview beside it shows every keystroke.

import { Check, Plus, X } from 'lucide-react'
import type { PageInfo, PageTheme } from '../../services/publicAgents'
import { inputCls, labelCls } from '../console/parts'

export interface LookDraft {
  title: string
  tagline: string
  welcome: string
  starters: string[]
  accent: string
  theme: PageTheme
}

const SWATCHES = ['#7c5cff', '#4f46e5', '#2563eb', '#0284c7', '#0d9488', '#059669',
  '#65a30d', '#d97706', '#ea580c', '#e11d48', '#db2777', '#475569']

const THEMES: { value: PageTheme; label: string; hint: string }[] = [
  { value: 'auto', label: 'Auto', hint: 'Follows each visitor’s device' },
  { value: 'light', label: 'Light', hint: 'Always light' },
  { value: 'dark', label: 'Dark', hint: 'Always dark' },
]

const HEX = /^#[0-9a-f]{6}$/i

function Counter({ value, max }: { value: string; max: number }) {
  if (value.length < max * 0.8) return null
  return (
    <span className={`text-[11px] tabular-nums ${value.length >= max ? 'text-amber-600 dark:text-amber-400' : 'text-zinc-500'}`}>
      {value.length}/{max}
    </span>
  )
}

function Label({ htmlFor, children, value, max }: { htmlFor: string; children: string; value: string; max: number }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <label htmlFor={htmlFor} className={labelCls}>{children}</label>
      <Counter value={value} max={max} />
    </div>
  )
}

export function LookEditor({ draft, onChange, info, agentName }: {
  draft: LookDraft
  onChange: (patch: Partial<LookDraft>) => void
  info: PageInfo
  agentName: string
}) {
  const lim = info.limits
  const accent = HEX.test(draft.accent) ? draft.accent.toLowerCase() : info.defaults.accent
  const setStarter = (i: number, v: string) => onChange({ starters: draft.starters.map((s, j) => (j === i ? v : s)) })
  const dropStarter = (i: number) => onChange({ starters: draft.starters.filter((_, j) => j !== i) })

  return (
    <div className="space-y-5">
      <div>
        <Label htmlFor="pub-title" value={draft.title} max={lim.title}>Name on the page</Label>
        <input id="pub-title" className={inputCls} value={draft.title} maxLength={lim.title}
          placeholder={agentName} onChange={(e) => onChange({ title: e.target.value })} />
      </div>
      <div>
        <Label htmlFor="pub-tagline" value={draft.tagline} max={lim.tagline}>Tagline</Label>
        <input id="pub-tagline" className={inputCls} value={draft.tagline} maxLength={lim.tagline}
          placeholder="What it helps with, in a line" onChange={(e) => onChange({ tagline: e.target.value })} />
      </div>
      <div>
        <Label htmlFor="pub-welcome" value={draft.welcome} max={lim.welcome}>Welcome</Label>
        <textarea id="pub-welcome" rows={3} className={`${inputCls} resize-y`} value={draft.welcome} maxLength={lim.welcome}
          placeholder="Shown at the top of a new chat. **Bold** and lists work."
          onChange={(e) => onChange({ welcome: e.target.value })} />
      </div>

      <div>
        <div className="flex items-baseline justify-between gap-2">
          <span className={labelCls}>Starter prompts</span>
          <span className="text-[11px] text-zinc-500">{draft.starters.length}/{lim.starters}</span>
        </div>
        <div className="space-y-2">
          {draft.starters.map((s, i) => (
            <div key={i} className="flex items-center gap-2">
              <input className={inputCls} value={s} maxLength={lim.starter} aria-label={`Starter prompt ${i + 1}`}
                placeholder="A question a visitor might start with" onChange={(e) => setStarter(i, e.target.value)} />
              <button type="button" onClick={() => dropStarter(i)} aria-label={`Remove starter prompt ${i + 1}`}
                className="shrink-0 rounded-lg p-2 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200">
                <X className="h-4 w-4" />
              </button>
            </div>
          ))}
          {draft.starters.length < lim.starters && (
            <button type="button" onClick={() => onChange({ starters: [...draft.starters, ''] })}
              className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-xs font-medium text-violet-600 hover:bg-violet-500/10 dark:text-violet-300">
              <Plus className="h-3.5 w-3.5" /> Add a starter
            </button>
          )}
        </div>
      </div>

      <div>
        <span className={labelCls}>Colour</span>
        <div className="flex flex-wrap items-center gap-2" role="radiogroup" aria-label="Colour">
          {SWATCHES.map((c) => {
            const on = accent === c
            return (
              <button key={c} type="button" role="radio" aria-checked={on} aria-label={c} title={c}
                onClick={() => onChange({ accent: c })}
                className={`flex h-7 w-7 items-center justify-center rounded-full transition-transform hover:scale-110 ${on ? 'ring-2 ring-zinc-100 ring-offset-2 ring-offset-zinc-950' : ''}`}
                style={{ background: c }}>
                {on && <Check className="h-3.5 w-3.5 text-white" />}
              </button>
            )
          })}
          <label className="relative flex h-7 items-center gap-1.5 rounded-full border border-zinc-700 pl-1 pr-2.5 text-xs text-zinc-400 hover:border-zinc-500"
            title="Your own colour">
            <span className="h-5 w-5 rounded-full" style={{ background: accent }} aria-hidden="true" />
            <span className="font-mono">{accent}</span>
            <input type="color" value={accent} onChange={(e) => onChange({ accent: e.target.value.toLowerCase() })}
              aria-label="Pick your own colour" className="absolute inset-0 cursor-pointer opacity-0" />
          </label>
        </div>
      </div>

      <div>
        <span className={labelCls}>Theme</span>
        <div role="radiogroup" aria-label="Theme" className="grid grid-cols-3 gap-2">
          {THEMES.map((t) => {
            const on = draft.theme === t.value
            return (
              <button key={t.value} type="button" role="radio" aria-checked={on} onClick={() => onChange({ theme: t.value })}
                className={`rounded-xl border px-3 py-2 text-left transition-colors ${on
                  ? 'border-violet-500/60 bg-violet-500/10' : 'border-zinc-800 hover:border-zinc-600'}`}>
                <span className={`block text-sm font-medium ${on ? 'text-violet-700 dark:text-violet-200' : 'text-zinc-200'}`}>{t.label}</span>
                <span className="block text-[11px] leading-snug text-zinc-500">{t.hint}</span>
              </button>
            )
          })}
        </div>
      </div>

      {info.disclaimer && (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 px-3.5 py-2.5 text-xs leading-relaxed text-zinc-400">
          <span className="font-medium text-zinc-300">Shown with every chat</span> (from the agent’s archetype):{' '}
          {info.disclaimer}
        </div>
      )}
    </div>
  )
}
