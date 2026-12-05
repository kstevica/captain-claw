// Two letters for an avatar: the first letters of the first and last words
// ("Harbor Tax Desk" → HD), or the first two of a single word. The public
// page and the owner's Share dialog use the same, so they match.
export function initials(name: string): string {
  const words = name.replace(/[^\p{L}\p{N}\s]/gu, ' ').split(/\s+/).filter(Boolean)
  if (!words.length) return '✦'
  const first = [...words[0]][0] || ''
  const second = words.length > 1 ? [...words[words.length - 1]][0] || '' : [...words[0]][1] || ''
  return (first + second).toUpperCase()
}
