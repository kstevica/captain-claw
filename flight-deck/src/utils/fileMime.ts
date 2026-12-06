// A file's type for the phone's share sheet. Downloads are served as
// octet-stream, which a share sheet can't offer to any app, so the type comes
// from what the listing says, then what was served, then the name.

const MIME_BY_EXT: Record<string, string> = {
  '.md': 'text/markdown', '.txt': 'text/plain', '.csv': 'text/csv', '.tsv': 'text/tab-separated-values',
  '.json': 'application/json', '.html': 'text/html', '.htm': 'text/html', '.xml': 'application/xml',
  '.pdf': 'application/pdf', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
  '.gif': 'image/gif', '.webp': 'image/webp', '.svg': 'image/svg+xml', '.heic': 'image/heic',
  '.mp3': 'audio/mpeg', '.m4a': 'audio/mp4', '.wav': 'audio/wav', '.ogg': 'audio/ogg',
  '.mp4': 'video/mp4', '.mov': 'video/quicktime', '.webm': 'video/webm', '.zip': 'application/zip',
  '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
}

export function mimeFor(filename: string, served: string, listed?: string): string {
  const generic = (t?: string) => !t || t === 'application/octet-stream'
  if (!generic(listed)) return listed!
  if (!generic(served)) return served
  const dot = filename.lastIndexOf('.')
  return MIME_BY_EXT[dot >= 0 ? filename.slice(dot).toLowerCase() : ''] || 'application/octet-stream'
}
