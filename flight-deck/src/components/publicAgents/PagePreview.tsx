// The visitor's page as the owner edits its look: the real page (the public
// bundle) in an iframe at /a/_preview, fed the draft by postMessage. It makes
// no request of its own (src/public/preview.ts) and nothing here is saved.

import { useCallback, useEffect, useRef, useState } from 'react'
import { Moon, Sun } from 'lucide-react'
import type { PageTheme, PageStatus } from '../../services/publicAgents'

export interface PreviewPage {
  title: string
  tagline: string
  welcome: string
  starters: string[]
  accent: string
  theme: PageTheme
  disclaimer: string
  status: PageStatus | ''
  files: boolean
  /** New visitors get a code of their own: the arrival shows Start. */
  auto: boolean
  /** The picture the owner gave the agent (an image as a blob: URL of this deck). */
  picture: { emoji: string } | { image: string } | null
  /** A creator's page names them and the deck in its footer. */
  made_by?: { name: string; deck: string } | null
  /** The page's Share button (Settings). */
  share?: boolean
}

export type PreviewScreen = 'gate' | 'chat'

// The frame shows a phone's page (390 × 780 CSS px) at this scale.
const PHONE = { w: 390, h: 780 }
const SCALE = 0.7

export function PagePreview({ page, screen: shown, onScreen }: {
  page: PreviewPage
  /** The screen shown, when the editor picks it (it turns to the part being edited). */
  screen?: PreviewScreen
  onScreen?: (s: PreviewScreen) => void
}) {
  const frame = useRef<HTMLIFrameElement | null>(null)
  const [own, setOwn] = useState<PreviewScreen>('gate')
  const screen = shown ?? own
  const setScreen = onScreen ?? setOwn
  const [auto, setAuto] = useState<'light' | 'dark'>('light')
  const forced = page.theme === 'light' || page.theme === 'dark' ? page.theme : null
  const theme = forced ?? auto

  const post = useCallback(() => {
    frame.current?.contentWindow?.postMessage(
      { type: 'fd-public-preview', page, screen, theme }, window.location.origin)
  }, [page, screen, theme])

  useEffect(() => {
    const onReady = (e: MessageEvent) => {
      if (e.origin !== window.location.origin || e.source !== frame.current?.contentWindow) return
      if ((e.data as { type?: string } | null)?.type === 'fd-public-preview-ready') post()
    }
    window.addEventListener('message', onReady)
    return () => window.removeEventListener('message', onReady)
  }, [post])
  useEffect(() => { post() }, [post])

  return (
    <div className="flex flex-col items-center">
      <div className="mb-3 flex items-center gap-2">
        <div role="radiogroup" aria-label="Screen" className="inline-flex rounded-lg border border-zinc-800 bg-zinc-950/60 p-0.5 text-xs">
          {(['gate', 'chat'] as const).map((s) => (
            <button key={s} type="button" role="radio" aria-checked={screen === s} onClick={() => setScreen(s)}
              className={`rounded-md px-2.5 py-1 font-medium transition-colors ${screen === s ? 'bg-zinc-800 text-zinc-100' : 'text-zinc-500 hover:text-zinc-200'}`}>
              {s === 'gate' ? 'Arrival' : 'Chat'}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => setAuto(theme === 'dark' ? 'light' : 'dark')}
          disabled={!!forced}
          title={forced ? `The page is always ${forced}` : `Show it ${theme === 'dark' ? 'light' : 'dark'}`}
          aria-label={forced ? `The page is always ${forced}` : `Show it ${theme === 'dark' ? 'light' : 'dark'}`}
          className="rounded-lg border border-zinc-800 p-1.5 text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-100 disabled:opacity-40 disabled:hover:bg-transparent"
        >
          {theme === 'dark' ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
        </button>
      </div>
      <div className="rounded-[2.4rem] bg-zinc-800 p-[9px] shadow-2xl shadow-black/40 ring-1 ring-zinc-700/60">
        <div className="relative overflow-hidden rounded-[1.9rem] bg-black"
          style={{ width: PHONE.w * SCALE, height: PHONE.h * SCALE }}>
          <iframe
            ref={frame}
            src="/a/_preview"
            title="Preview of the visitor’s page"
            onLoad={post}
            className="absolute left-0 top-0 origin-top-left border-0"
            style={{ width: PHONE.w, height: PHONE.h, transform: `scale(${SCALE})` }}
          />
        </div>
      </div>
      <p className="mt-3 text-center text-[11px] text-zinc-500">
        {forced ? `Always ${forced}` : 'Light or dark: each visitor’s device chooses'}
      </p>
    </div>
  )
}
