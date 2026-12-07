// Captain for Chrome — the whole page as one .html file, where the browser
// can't save it as .mhtml (Firefox has no pageCapture).
//
// snapshotHtml runs INSIDE the page (chrome.scripting.executeScript's func):
// it must not use anything from this module's scope. It keeps the page as it
// is now — the DOM after scripts drew it, what's typed into fields — with the
// styles it could read written into the file, addresses made absolute (a
// <base> for the rest), and no scripts: it opens offline as the page looked,
// though its pictures still load from the site.

export function snapshotHtml(maxChars = 24 * 1024 * 1024) {
  const live = document.documentElement
  const copy = live.cloneNode(true)
  const pairs = (sel) => [Array.from(live.querySelectorAll(sel)), Array.from(copy.querySelectorAll(sel))]

  // What's in the fields now (a clone keeps only what the HTML said).
  const [fieldsLive, fieldsCopy] = pairs('input, textarea, select')
  fieldsLive.forEach((el, i) => {
    const c = fieldsCopy[i]
    if (!c) return
    if (el.tagName === 'TEXTAREA') c.textContent = el.value
    else if (el.tagName === 'SELECT') Array.from(el.options).forEach((o, j) => { if (c.options[j]) c.options[j].toggleAttribute('selected', o.selected) })
    else if (el.type === 'checkbox' || el.type === 'radio') c.toggleAttribute('checked', el.checked)
    else if (el.type !== 'password' && el.type !== 'file') c.setAttribute('value', el.value)
  })

  // Styles: every rule this page could read, in one <style>; a sheet from
  // another site that won't be read keeps its link (absolute).
  let css = ''
  const [sheetsLive, sheetsCopy] = pairs('link[rel~="stylesheet"], style')
  sheetsLive.forEach((el, i) => {
    const c = sheetsCopy[i]
    let rules = null
    try { rules = el.sheet ? Array.from(el.sheet.cssRules).map((r) => r.cssText).join('\n') : null } catch { rules = null }
    if (rules === null) {
      if (el.tagName === 'LINK' && c) c.setAttribute('href', el.href)
      return
    }
    const media = el.media && el.media !== 'all' ? el.media : ''
    css += media ? `@media ${media} {\n${rules}\n}\n` : `${rules}\n`
    if (c) c.remove()
  })
  for (const sheet of document.adoptedStyleSheets || []) {
    try { css += Array.from(sheet.cssRules).map((r) => r.cssText).join('\n') + '\n' } catch { /* not readable */ }
  }

  // Addresses made absolute; scripts and handlers out.
  const abs = (v) => { try { return new URL(v, document.baseURI).href } catch { return v } }
  for (const el of copy.querySelectorAll('script, noscript, iframe[srcdoc], base')) el.remove()
  for (const el of copy.querySelectorAll('[src]')) el.setAttribute('src', abs(el.getAttribute('src')))
  for (const el of copy.querySelectorAll('a[href], area[href], link[href]')) el.setAttribute('href', abs(el.getAttribute('href')))
  for (const el of copy.querySelectorAll('img[srcset], source[srcset]')) {
    el.setAttribute('srcset', el.getAttribute('srcset').split(',').map((part) => {
      const [url, ...rest] = part.trim().split(/\s+/)
      return [abs(url), ...rest].join(' ')
    }).join(', '))
  }
  for (const el of copy.querySelectorAll('*')) {
    for (const a of Array.from(el.attributes)) if (/^on/i.test(a.name)) el.removeAttribute(a.name)
  }

  let head = copy.querySelector('head')
  if (!head) { head = document.createElement('head'); copy.insertBefore(head, copy.firstChild) }
  const base = document.createElement('base')
  base.href = document.baseURI
  head.insertBefore(base, head.firstChild)
  const charset = document.createElement('meta')
  charset.setAttribute('charset', 'utf-8')
  head.insertBefore(charset, head.firstChild)
  for (const m of copy.querySelectorAll('meta[charset], meta[http-equiv="Content-Type" i]')) if (m !== charset) m.remove()
  if (css) {
    const style = document.createElement('style')
    style.textContent = css
    head.appendChild(style)
  }
  const from = location.href.replace(/--/g, '%2D%2D')
  const html = `<!DOCTYPE html>\n<!-- Saved from ${from} on ${new Date().toISOString()} -->\n${copy.outerHTML}`
  return html.length > maxChars ? null : html
}
