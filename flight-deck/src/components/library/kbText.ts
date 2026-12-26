// Shared by Library → Knowledge bases and its groups (KnowledgeBases.tsx, KbGroups.tsx).

export const message = (e: unknown) => (e instanceof Error ? e.message : String(e))
export const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`
export const ago = (epoch: number) => {
  const s = Math.max(0, Date.now() / 1000 - epoch)
  if (s < 90) return 'just now'
  if (s < 3600) return `${Math.round(s / 60)} min ago`
  if (s < 86400) return `${Math.round(s / 3600)} h ago`
  return `${plural(Math.round(s / 86400), 'day')} ago`
}

export const primaryBtn = 'inline-flex h-9 items-center justify-center gap-1.5 rounded-full bg-violet-600 px-4 text-sm font-medium text-white shadow-sm transition-colors hover:bg-violet-500 disabled:opacity-50'
export const quietBtn = 'inline-flex h-9 items-center justify-center gap-1.5 rounded-full border border-zinc-800 px-3.5 text-sm text-zinc-300 transition-colors hover:bg-zinc-800/60 hover:text-zinc-100 disabled:opacity-50'
