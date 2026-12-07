// A public page's address: /a/<slug>.

const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/

/** What is wrong with an address the owner typed ('' when nothing). */
export function slugProblem(slug: string): string {
  if (!slug) return 'Type an address'
  if (slug.length > 48) return 'At most 48 characters'
  if (!SLUG_RE.test(slug)) return 'Lowercase letters, digits and single dashes'
  return ''
}
