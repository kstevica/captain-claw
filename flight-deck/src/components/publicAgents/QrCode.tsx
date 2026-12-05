// A QR code of a public page's link (or a code's magic link), to print on a
// card or show on a screen. The encoder (uqr, ~10 KB) loads only when one is
// shown. Always dark on white, whatever the deck's theme: that is what
// cameras read best.

import { useEffect, useState } from 'react'
import { Download, Loader2, QrCode as QrIcon } from 'lucide-react'
import { saveBlob } from '../../services/publicAgents'
import { Button } from '../console/parts'
import { CopyButton, InnerDialog } from './bits'

type Matrix = boolean[][]

const QUIET = 4 // modules of white around it, as the standard asks

function useMatrix(text: string): Matrix | null {
  const [made, setMade] = useState<{ text: string; data: Matrix } | null>(null)
  useEffect(() => {
    let live = true
    import('uqr')
      .then(({ encode }) => { if (live) setMade({ text, data: encode(text, { ecc: 'M', border: 0 }).data }) })
      .catch(() => { /* no QR: the link is still there to copy */ })
    return () => { live = false }
  }, [text])
  return made && made.text === text ? made.data : null
}

function pathOf(m: Matrix): string {
  let d = ''
  m.forEach((row, y) => row.forEach((on, x) => { if (on) d += `M${x + QUIET} ${y + QUIET}h1v1h-1z` }))
  return d
}

function svgOf(m: Matrix): string {
  const size = m.length + QUIET * 2
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size} ${size}" shape-rendering="crispEdges">`
    + `<rect width="${size}" height="${size}" fill="#ffffff"/><path d="${pathOf(m)}" fill="#111114"/></svg>`
}

function pngOf(m: Matrix, scale = 16): Promise<Blob | null> {
  const size = (m.length + QUIET * 2) * scale
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')
  if (!ctx) return Promise.resolve(null)
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, size, size)
  ctx.fillStyle = '#111114'
  m.forEach((row, y) => row.forEach((on, x) => {
    if (on) ctx.fillRect((x + QUIET) * scale, (y + QUIET) * scale, scale, scale)
  }))
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'))
}

export function QrImage({ text, size = 200, label }: { text: string; size?: number; label: string }) {
  const m = useMatrix(text)
  if (!m) {
    return (
      <span className="flex items-center justify-center rounded-xl bg-white" style={{ width: size, height: size }}>
        <Loader2 className="h-5 w-5 animate-spin text-zinc-400" />
      </span>
    )
  }
  const n = m.length + QUIET * 2
  return (
    <svg role="img" aria-label={label} viewBox={`0 0 ${n} ${n}`} width={size} height={size}
      shapeRendering="crispEdges" className="rounded-xl">
      <rect width={n} height={n} fill="#ffffff" />
      <path d={pathOf(m)} fill="#111114" />
    </svg>
  )
}

/** The QR, big, with the link under it and downloads. */
export function QrDialog({ text, title, hint, filename, onClose }: {
  text: string
  title: string
  hint: string
  filename: string
  onClose: () => void
}) {
  const m = useMatrix(text)
  const png = async () => {
    if (!m) return
    const blob = await pngOf(m)
    if (blob) saveBlob(blob, `${filename}.png`)
  }
  const svg = () => { if (m) saveBlob(new Blob([svgOf(m)], { type: 'image/svg+xml' }), `${filename}.svg`) }
  return (
    <InnerDialog
      title={title}
      icon={QrIcon}
      onClose={onClose}
      footer={(
        <>
          <Button icon={Download} onClick={svg} disabled={!m}>SVG</Button>
          <Button icon={Download} variant="primary" onClick={png} disabled={!m}>Download PNG</Button>
        </>
      )}
    >
      <div className="flex flex-col items-center text-center">
        <div className="rounded-2xl bg-white p-2 shadow-sm ring-1 ring-zinc-800">
          <QrImage text={text} size={232} label={`QR code for ${text}`} />
        </div>
        <p className="mt-3 max-w-xs text-xs leading-relaxed text-zinc-500">{hint}</p>
        <div className="mt-3 flex max-w-full items-center gap-1 rounded-xl border border-zinc-800 bg-zinc-900/60 py-1 pl-3 pr-1">
          <span className="min-w-0 truncate font-mono text-[11px] text-zinc-300">{text}</span>
          <CopyButton text={text} compact label="Copy link" />
        </div>
      </div>
    </InnerDialog>
  )
}
