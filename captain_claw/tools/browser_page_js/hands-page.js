// Captain for Chrome — page helpers for an agent's browser tool.
//
// The service worker (hands.js) evaluates this through the debugger in an
// isolated world of the page, so the page's own scripts can neither see nor
// change any of it. It describes the page with refs (ref_12) an agent can
// point at, finds things, fills fields and says where an element is, so the
// worker can click it with real input events. It defines
// globalThis.__captainHands once per document; refs last until the page
// navigates. In a frame from another site the worker sets
// globalThis.__captainRefPrefix first ("f2_"), so its refs (ref_f2_5) never
// collide with the page's. Where Chrome keeps the debugger off the tab (another
// extension's frame is in the page) the worker runs this through
// chrome.scripting in Captain's own isolated world instead, prefix "p"
// (ref_p12), and clicks and types with press and typeIn below.

(() => {
  if (globalThis.__captainHands) return

  const refs = new Map()      // 'ref_12' → WeakRef(element)
  const ids = new WeakMap()   // element → 'ref_12'
  let next = 1

  const MAX_WALK = 12000
  const SKIP_TAGS = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'HEAD', 'META', 'LINK', 'BR', 'WBR', 'PATH', 'DEFS', 'SYMBOL', 'USE'])
  const INTERACTIVE_ROLES = new Set(['button', 'link', 'checkbox', 'radio', 'textbox', 'searchbox', 'combobox', 'listbox',
    'option', 'slider', 'spinbutton', 'switch', 'tab', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'treeitem'])
  const TEXT_ROLES = new Set(['heading', 'paragraph', 'listitem', 'cell', 'columnheader', 'rowheader', 'label', 'caption', 'term', 'definition', 'status', 'alert'])
  const SHOWN_ROLES = new Set(['navigation', 'main', 'banner', 'contentinfo', 'complementary', 'form', 'dialog', 'alertdialog', 'search',
    'table', 'row', 'list', 'img', 'iframe', 'region', 'tablist', 'menu', 'menubar', 'toolbar', 'grid', 'tree', 'group', 'figure'])

  const oneLine = (s) => String(s == null ? '' : s).replace(/\s+/g, ' ').trim()
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s)
  const q = (s) => JSON.stringify(s)

  function refOf(el) {
    let id = ids.get(el)
    if (!id) {
      id = `ref_${globalThis.__captainRefPrefix || ''}${next++}`
      ids.set(el, id)
      refs.set(id, new WeakRef(el))
    }
    return id
  }

  function byRef(ref) {
    const id = String(ref || '').trim()
    if (!id) throw new Error('Give a ref (like ref_12) from read_page or find.')
    const el = refs.get(id)?.deref()
    if (!el || !el.isConnected) throw new Error(`${id} isn't on the page any more (it changed or navigated) — read the page again for fresh refs.`)
    return el
  }

  function roleOf(el) {
    const explicit = (el.getAttribute('role') || '').trim().split(/\s+/)[0].toLowerCase()
    if (explicit && explicit !== 'presentation' && explicit !== 'none' && explicit !== 'generic') return explicit
    const tag = el.tagName
    switch (tag) {
      case 'A': case 'AREA': return el.hasAttribute('href') ? 'link' : ''
      case 'BUTTON': case 'SUMMARY': return 'button'
      case 'SELECT': return el.multiple || el.size > 1 ? 'listbox' : 'combobox'
      case 'TEXTAREA': return 'textbox'
      case 'OPTION': return 'option'
      case 'IMG': return el.getAttribute('alt') === '' ? '' : 'img'
      case 'H1': case 'H2': case 'H3': case 'H4': case 'H5': case 'H6': return 'heading'
      case 'NAV': return 'navigation'
      case 'MAIN': return 'main'
      case 'HEADER': return el.closest('article,section,main,aside,nav') ? '' : 'banner'
      case 'FOOTER': return el.closest('article,section,main,aside,nav') ? '' : 'contentinfo'
      case 'ASIDE': return 'complementary'
      case 'FORM': return 'form'
      case 'DIALOG': return 'dialog'
      case 'TABLE': return 'table'
      case 'TR': return 'row'
      case 'TD': return 'cell'
      case 'TH': return el.scope === 'row' ? 'rowheader' : 'columnheader'
      case 'CAPTION': return 'caption'
      case 'UL': case 'OL': return 'list'
      case 'LI': return 'listitem'
      case 'DT': return 'term'
      case 'DD': return 'definition'
      case 'P': return 'paragraph'
      case 'LABEL': return 'label'
      case 'FIGURE': return 'figure'
      case 'FIELDSET': return 'group'
      case 'IFRAME': case 'FRAME': return 'iframe'
      case 'INPUT': {
        const t = (el.type || 'text').toLowerCase()
        if (t === 'hidden') return ''
        if (t === 'button' || t === 'submit' || t === 'reset' || t === 'image') return 'button'
        if (t === 'checkbox') return 'checkbox'
        if (t === 'radio') return 'radio'
        if (t === 'range') return 'slider'
        if (t === 'number') return 'spinbutton'
        if (t === 'search') return 'searchbox'
        if (t === 'file') return 'file'
        return 'textbox'
      }
    }
    if (el.isContentEditable && el.hasAttribute('contenteditable')) return 'textbox'
    return ''
  }

  function isInteractive(el, role) {
    if (INTERACTIVE_ROLES.has(role) || role === 'file') return true
    if (el.tagName === 'INPUT' && el.type !== 'hidden') return true
    if (el.hasAttribute('onclick')) return true
    const ti = el.getAttribute('tabindex')
    return ti !== null && Number(ti) >= 0 && el !== el.ownerDocument.body
  }

  function styleOf(el) {
    try { return el.ownerDocument.defaultView.getComputedStyle(el) } catch { return null }
  }

  // Clickable for a person even without a role: a pointer cursor its parent doesn't have.
  function looksClickable(el, style) {
    if (!style || style.cursor !== 'pointer') return false
    const ps = el.parentElement ? styleOf(el.parentElement) : null
    return !ps || ps.cursor !== 'pointer'
  }

  function textOfIds(el, attr) {
    const doc = el.ownerDocument
    return oneLine((el.getAttribute(attr) || '').split(/\s+/).map((id) => doc.getElementById(id)?.innerText || '').join(' '))
  }

  function nameOf(el, role) {
    const aria = oneLine(el.getAttribute('aria-label'))
    if (aria) return clip(aria, 140)
    if (el.hasAttribute('aria-labelledby')) {
      const t = textOfIds(el, 'aria-labelledby')
      if (t) return clip(t, 140)
    }
    const tag = el.tagName
    if (el.labels && el.labels.length) {
      const t = oneLine(el.labels[0].innerText)
      if (t) return clip(t, 140)
    }
    if (tag === 'IMG' || tag === 'AREA') return clip(oneLine(el.getAttribute('alt') || el.getAttribute('title')), 140)
    if (tag === 'INPUT') {
      const t = (el.type || '').toLowerCase()
      if (t === 'submit' || t === 'button' || t === 'reset') return clip(oneLine(el.value) || (t === 'submit' ? 'Submit' : t === 'reset' ? 'Reset' : ''), 140)
      if (t === 'image') return clip(oneLine(el.alt || el.value || 'Submit'), 140)
    }
    if (tag === 'INPUT' || tag === 'TEXTAREA' || role === 'textbox' || role === 'searchbox' || role === 'combobox') {
      const t = oneLine(el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('name'))
      if (t) return clip(t, 140)
    }
    if (tag === 'SELECT') return clip(oneLine(el.getAttribute('title') || el.getAttribute('name')), 140)
    if (tag === 'IFRAME' || tag === 'FRAME') return clip(oneLine(el.getAttribute('title') || el.getAttribute('name')), 140)
    const title = oneLine(el.getAttribute('title'))
    const text = oneLine(el.innerText || el.textContent)
    if (text) return clip(text, TEXT_ROLES.has(role) ? 240 : 140)
    return clip(title, 140)
  }

  function shortHref(el) {
    const raw = el.getAttribute('href') || ''
    if (!raw || raw.startsWith('javascript:')) return ''
    try {
      const u = new URL(raw, el.ownerDocument.baseURI)
      const here = new URL(el.ownerDocument.baseURI)
      return clip(u.origin === here.origin ? (u.pathname + u.search + u.hash) : u.href, 140)
    } catch { return clip(raw, 140) }
  }

  function extras(el, role) {
    const out = []
    const tag = el.tagName
    if (role === 'link') {
      const h = shortHref(el)
      if (h) out.push(`href=${q(h)}`)
      if (el.target === '_blank') out.push('new-tab')
    }
    if (role === 'heading') out.push(`level=${/^H[1-6]$/.test(tag) ? tag[1] : (el.getAttribute('aria-level') || '2')}`)
    if (tag === 'INPUT' || tag === 'TEXTAREA') {
      const t = (el.type || 'text').toLowerCase()
      if (tag === 'INPUT' && !['text', 'checkbox', 'radio', 'submit', 'button', 'search'].includes(t)) out.push(`type=${t}`)
      if (t === 'checkbox' || t === 'radio') out.push(el.checked ? 'checked' : 'unchecked')
      else if (t === 'password') out.push(el.value ? 'value=(filled, hidden)' : 'empty')
      else if (t === 'file') out.push(el.files && el.files.length ? `files=${q(Array.from(el.files).map((f) => f.name).join(', '))}` : 'no file')
      else if (!['submit', 'button', 'reset', 'image'].includes(t)) {
        out.push(el.value ? `value=${q(clip(oneLine(el.value), 120))}` : 'empty')
        const ph = oneLine(el.getAttribute('placeholder'))
        if (ph && ph !== nameOf(el, role)) out.push(`placeholder=${q(clip(ph, 60))}`)
      }
    } else if (tag === 'SELECT') {
      const sel = Array.from(el.selectedOptions || []).map((o) => oneLine(o.text)).join(', ')
      out.push(`selected=${q(clip(sel, 80))}`)
      const opts = Array.from(el.options || []).slice(0, 12).map((o) => oneLine(o.text))
      if (opts.length) out.push(`options=${q(clip(opts.join(' | '), 240))}${el.options.length > 12 ? ` (+${el.options.length - 12} more)` : ''}`)
    } else if (role === 'textbox' && el.isContentEditable) {
      const t = oneLine(el.innerText)
      out.push(t ? `text=${q(clip(t, 120))}` : 'empty')
    }
    const ac = el.getAttribute('aria-checked')
    if (ac && !(tag === 'INPUT')) out.push(ac === 'true' ? 'checked' : ac === 'mixed' ? 'mixed' : 'unchecked')
    const ae = el.getAttribute('aria-expanded')
    if (ae) out.push(ae === 'true' ? 'expanded' : 'collapsed')
    if (el.getAttribute('aria-selected') === 'true') out.push('selected')
    if (el.getAttribute('aria-current') && el.getAttribute('aria-current') !== 'false') out.push('current')
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') out.push('disabled')
    if (el.required || el.getAttribute('aria-required') === 'true') out.push('required')
    if (el.readOnly) out.push('readonly')
    if (role === 'iframe') {
      let other = false
      try { other = !el.contentDocument } catch { other = true }
      const src = el.getAttribute('src') || ''
      if (src) { try { out.push(`src=${q(new URL(src, el.ownerDocument.baseURI).host)}`) } catch { /* not a URL */ } }
      if (other) out.push('(another site: not read — take a screenshot to see it, click by coordinate)')
    }
    return out.join(' ')
  }

  // Where *el* is in the top page's viewport (same-origin frames added up).
  function rectInTop(el) {
    const r = el.getBoundingClientRect()
    let x = r.left
    let y = r.top
    let win = el.ownerDocument.defaultView
    while (win && win !== win.top) {
      let fe = null
      try { fe = win.frameElement } catch { fe = null }
      if (!fe) break
      const fr = fe.getBoundingClientRect()
      x += fr.left + (fe.clientLeft || 0)
      y += fr.top + (fe.clientTop || 0)
      win = fe.ownerDocument.defaultView
    }
    return { left: x, top: y, width: r.width, height: r.height }
  }

  function inViewport(r) {
    return r.top < innerHeight && r.left < innerWidth && r.top + r.height > 0 && r.left + r.width > 0
  }

  function kids(el) {
    if (el.shadowRoot) return Array.from(el.shadowRoot.children)
    if (el.tagName === 'SLOT') {
      const assigned = el.assignedElements ? el.assignedElements({ flatten: true }) : []
      return assigned.length ? assigned : Array.from(el.children)
    }
    if (el.tagName === 'IFRAME' || el.tagName === 'FRAME') {
      try {
        const body = el.contentDocument && el.contentDocument.body
        return body ? [body] : []
      } catch { return [] }
    }
    return Array.from(el.children)
  }

  function ownText(el) {
    const nodes = el.shadowRoot ? el.shadowRoot.childNodes : el.childNodes
    let s = ''
    for (const n of nodes) if (n.nodeType === 3) s += ' ' + n.nodeValue
    return oneLine(s)
  }

  const HAS_INTERACTIVE = 'a[href],button,input:not([type=hidden]),select,textarea,summary,[role=button],[role=link],[role=checkbox],[role=radio],[role=tab],[role=menuitem],[role=switch],[role=textbox],[role=combobox],[contenteditable],[onclick]'

  function header() {
    const sh = Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0)
    return [
      `Page: ${clip(oneLine(document.title) || '(no title)', 160)} — ${location.href}`,
      `Viewport ${innerWidth}×${innerHeight} CSS px, scrolled to ${Math.round(scrollY)} of ${Math.round(sh)}${scrollX ? `, x ${Math.round(scrollX)}` : ''}`,
    ]
  }

  /** The page as a tree of what matters, every element with a ref. */
  function tree({ filter = 'interactive', refId = '', maxChars = 40000 } = {}) {
    const onlyInteractive = filter !== 'all'
    const lines = header()
    let size = lines.join('\n').length
    let walked = 0
    let cut = false
    let shown = 0
    const push = (s) => {
      if (cut) return
      if (size + s.length + 1 > maxChars) { cut = true; return }
      lines.push(s)
      size += s.length + 1
    }
    const start = refId ? byRef(refId) : document.body
    if (!start) return lines.join('\n') + '\n(the page has no body yet — it may still be loading)'
    if (refId) push(`Inside ${refId}:`)

    const walk = (el, depth) => {
      if (cut || walked > MAX_WALK) { cut = true; return }
      walked++
      if (SKIP_TAGS.has(el.tagName) || el.getAttribute('aria-hidden') === 'true') return
      const style = styleOf(el)
      if (style && style.display === 'none') return
      const hiddenHere = style && (style.visibility === 'hidden' || style.visibility === 'collapse')
      const role = roleOf(el)
      const r = el.getBoundingClientRect()
      const sized = r.width > 0 || r.height > 0 || (style && style.display === 'contents')
      const interactive = !hiddenHere && sized && (isInteractive(el, role) || looksClickable(el, style))
      if (onlyInteractive) {
        if (role === 'iframe' && !hiddenHere && r.width >= 30 && r.height >= 20) {
          let other = false
          try { other = !el.contentDocument } catch { other = true }
          if (other) {
            const box = rectInTop(el)
            const src = el.getAttribute('src') || ''
            let host = ''
            try { host = new URL(src, el.ownerDocument.baseURI).host } catch { host = '' }
            push(`- iframe${nameOf(el, role) ? ' ' + q(nameOf(el, role)) : ''} from ${host || 'another site'} at (${Math.round(box.left)}, ${Math.round(box.top)}), ${Math.round(box.width)}×${Math.round(box.height)} — another site's frame: its fields are listed after the page when they can be read; else click in it by coordinate, then type`)
            return
          }
        }
        if (interactive) {
          const name = nameOf(el, role)
          const off = inViewport(rectInTop(el)) ? '' : ' (off-screen)'
          push(`- ${role || 'clickable'}${name ? ' ' + q(name) : ''} [${refOf(el)}]${extras(el, role) ? ' ' + extras(el, role) : ''}${off}`)
          shown++
          if (el.tagName === 'SELECT' || el.tagName === 'TEXTAREA') return
        }
        for (const c of kids(el)) walk(c, 0)
        return
      }
      let shownHere = false
      if (!hiddenHere && sized) {
        if (interactive) {
          const name = nameOf(el, role)
          push(`${'  '.repeat(depth)}- ${role || 'clickable'}${name ? ' ' + q(name) : ''} [${refOf(el)}]${extras(el, role) ? ' ' + extras(el, role) : ''}`)
          shownHere = true
          shown++
          if (el.tagName === 'SELECT' || el.tagName === 'TEXTAREA' || el.tagName === 'BUTTON' || role === 'link') {
            if (!el.querySelector(HAS_INTERACTIVE)) return
          }
        } else if (TEXT_ROLES.has(role) && !el.querySelector(HAS_INTERACTIVE)) {
          const name = nameOf(el, role)
          if (name) push(`${'  '.repeat(depth)}- ${role} ${q(name)} [${refOf(el)}]${role === 'heading' ? ' ' + extras(el, role) : ''}`)
          return
        } else if (SHOWN_ROLES.has(role) || TEXT_ROLES.has(role)) {
          const name = role === 'img' || role === 'iframe' || role === 'dialog' || role === 'region' || role === 'form' ? nameOf(el, role) : ''
          if (role !== 'img' || name) {
            push(`${'  '.repeat(depth)}- ${role}${name ? ' ' + q(name) : ''} [${refOf(el)}]${role === 'iframe' ? ' ' + extras(el, role) : ''}`)
            shownHere = true
          }
        } else {
          const t = ownText(el)
          if (t && t.length > 1) push(`${'  '.repeat(depth)}- text ${q(clip(t, 240))}`)
        }
      }
      for (const c of kids(el)) walk(c, depth + (shownHere ? 1 : 0))
    }
    walk(start, 0)
    if (shown === 0 && onlyInteractive) lines.push('(nothing to click or fill here — try filter "all" or a screenshot)')
    if (cut) lines.push(`… (cut at ${maxChars.toLocaleString()} characters — read one part with ref_id, or use find)`)
    return lines.join('\n')
  }

  /** Elements matching *query* (words in their role, name, text, placeholder, value…). */
  function find({ query = '', max = 20 } = {}) {
    const words = oneLine(query).toLowerCase().split(' ').filter(Boolean)
    if (!words.length) throw new Error('Say what to find (query).')
    const hits = []
    let walked = 0
    const visit = (el) => {
      if (walked++ > MAX_WALK) return
      if (SKIP_TAGS.has(el.tagName) || el.getAttribute('aria-hidden') === 'true') return
      const style = styleOf(el)
      if (style && style.display === 'none') return
      const role = roleOf(el)
      const interactive = isInteractive(el, role) || looksClickable(el, style)
      const leaf = !el.firstElementChild
      if (interactive || role || leaf) {
        const r = rectInTop(el)
        if (r.width > 0 || r.height > 0) {
          const name = nameOf(el, role)
          const hay = [role, name, el.getAttribute('placeholder'), el.value && typeof el.value === 'string' ? el.value : '',
            el.getAttribute('title'), el.getAttribute('name'), el.id, el.getAttribute('aria-label'),
            el.tagName === 'A' ? el.getAttribute('href') : ''].map((s) => oneLine(s).toLowerCase()).join(' ')
          const matched = words.filter((w) => hay.includes(w)).length
          if (matched) {
            const all = matched === words.length
            hits.push({ el, role, name, score: matched + (all ? 10 : 0) + (interactive ? 2 : 0) + (inViewport(r) ? 0.5 : 0) - (name.length > 120 ? 1 : 0) })
          }
        }
      }
      for (const c of kids(el)) visit(c)
    }
    if (document.body) visit(document.body)
    // A container whose child matches just as well is noise.
    const kept = hits.filter((h) => !hits.some((o) => o !== h && o.score >= h.score && h.el.contains(o.el)))
    kept.sort((a, b) => b.score - a.score)
    const best = kept.length && kept[0].score >= 10 ? kept.filter((h) => h.score >= 10) : kept
    const out = best.slice(0, Math.max(1, Math.min(50, max))).map((h) => {
      const off = inViewport(rectInTop(h.el)) ? '' : ' (off-screen)'
      const ex = extras(h.el, h.role)
      return `- ${h.role || h.el.tagName.toLowerCase()}${h.name ? ' ' + q(h.name) : ''} [${refOf(h.el)}]${ex ? ' ' + ex : ''}${off}`
    })
    if (!out.length) return `Nothing on the page matches ${q(query)}.`
    return `${out.length} match${out.length === 1 ? '' : 'es'} for ${q(query)}${best.length > out.length ? ` (of ${best.length})` : ''}:\n${out.join('\n')}`
  }

  function describe(el) {
    const role = roleOf(el)
    const name = nameOf(el, role)
    return `${role || el.tagName.toLowerCase()}${name ? ' ' + q(clip(name, 80)) : ''}`
  }

  function centerOf(el) {
    let target = el
    let r = rectInTop(el)
    if ((r.width < 1 || r.height < 1) && el.labels && el.labels.length) {
      target = el.labels[0]
      r = rectInTop(target)
    }
    if ((r.width < 1 || r.height < 1) && el.parentElement) {
      target = el.parentElement
      r = rectInTop(target)
    }
    return { target, r }
  }

  /** Where to click *el*: scrolled into view, its middle, and whether something covers it. */
  function pointAt(el) {
    let { r } = centerOf(el)
    const vw = innerWidth
    const vh = innerHeight
    if (!(r.top >= 0 && r.left >= 0 && r.top + r.height <= vh && r.left + r.width <= vw)) {
      el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' })
      r = centerOf(el).r
    }
    const x = Math.round(Math.min(Math.max(r.left + r.width / 2, 1), vw - 1))
    const y = Math.round(Math.min(Math.max(r.top + r.height / 2, 1), vh - 1))
    let covered = ''
    if (el.ownerDocument === document) {
      const hit = document.elementFromPoint(x, y)
      if (hit && hit !== el && !el.contains(hit) && !hit.contains(el) && !(el.labels && Array.from(el.labels).some((l) => l.contains(hit)))) {
        covered = describe(hit)
      }
    }
    return { x, y, width: Math.round(r.width), height: Math.round(r.height), what: describe(el), ref: refOf(el), covered,
             visible: r.width > 0 && r.height > 0 }
  }

  function point({ ref } = {}) {
    return pointAt(byRef(ref))
  }

  /** The old way of pointing: a CSS selector, visible text, or a role and its name, nth for the n-th. */
  function pointBy(how = {}) {
    const { el, note } = findOne(how)
    const p = pointAt(el)
    if (note) p.note = note
    return p
  }

  function findOne({ selector = '', text = '', role = '', nth = null } = {}) {
    let found = []
    const want = oneLine(text).toLowerCase()
    if (selector) {
      try { found = Array.from(document.querySelectorAll(selector)) } catch { throw new Error(`${q(selector)} isn't a CSS selector.`) }
    } else if (role) {
      const all = document.body ? document.body.querySelectorAll('*') : []
      for (const el of all) {
        if (roleOf(el) !== role.toLowerCase()) continue
        if (want && !nameOf(el, role).toLowerCase().includes(want)) continue
        found.push(el)
      }
    } else if (want) {
      const all = document.body ? document.body.querySelectorAll('*') : []
      const exact = []
      const partial = []
      for (const el of all) {
        if (SKIP_TAGS.has(el.tagName)) continue
        const r = el.getBoundingClientRect()
        if (!r.width && !r.height) continue
        const t = oneLine(el.innerText || el.value || el.getAttribute('aria-label') || '').toLowerCase()
        if (!t || t.length > 400) continue
        if (t === want) exact.push(el)
        else if (t.includes(want)) partial.push(el)
      }
      const leafy = (list) => list.filter((el) => !list.some((o) => o !== el && el.contains(o)))
      found = leafy(exact).length ? leafy(exact) : leafy(partial)
      found.sort((a, b) => Number(isInteractive(b, roleOf(b))) - Number(isInteractive(a, roleOf(a))))
    } else {
      throw new Error('Point at something: ref (best), coordinate, selector, text, or role.')
    }
    const visible = found.filter((el) => { const r = el.getBoundingClientRect(); return r.width > 0 || r.height > 0 })
    const list = visible.length ? visible : found
    if (!list.length) throw new Error(`Nothing on the page matches ${selector ? q(selector) : role ? `role=${role}${want ? ` named ${q(text)}` : ''}` : q(text)}.`)
    const i = nth === null || nth === undefined ? 0 : Number(nth)
    if (i < 0 || i >= list.length) throw new Error(`There are ${list.length} matches; nth=${i} is out of range.`)
    return { el: list[i], note: list.length > 1 && (nth === null || nth === undefined) ? `${list.length} matched; used the first (nth=0).` : '' }
  }

  // ── without the debugger ──
  // Where Chrome keeps the debugger off the tab (another extension put a frame
  // of its own in the page), the worker runs these through chrome.scripting:
  // a click and typing made of DOM events, scrolling by script. Firefox has
  // no debugger at all, so there every act is made so — clicks at a point,
  // double and right clicks, hovering, dragging and keys too, each with what
  // a browser would do for it (a field's Enter submits its form, Tab moves on).

  const isMod = (mods, bit) => !!(mods & bit)   // 1 alt, 2 ctrl, 4 meta, 8 shift

  function mouseInit(x, y, { button = 0, buttons = 0, detail = 0, mods = 0 } = {}) {
    return { bubbles: true, cancelable: true, composed: true, clientX: x, clientY: y, screenX: x + (window.screenX || 0),
      screenY: y + (window.screenY || 0), button, buttons, detail, altKey: isMod(mods, 1), ctrlKey: isMod(mods, 2),
      metaKey: isMod(mods, 4), shiftKey: isMod(mods, 8) }
  }

  function pointerInit(init) {
    return { ...init, pointerId: 1, pointerType: 'mouse', isPrimary: true, width: 1, height: 1, pressure: init.buttons ? 0.5 : 0 }
  }

  /** The element at a point of the viewport (CSS px) — inside open shadow
   * roots and this site's frames, where the pointer would land — and the
   * point in that element's own document. */
  function atPoint(x, y) {
    let doc = document
    let ox = 0
    let oy = 0
    let el = doc.elementFromPoint(x, y)
    for (let depth = 0; el && depth < 8; depth++) {
      if (el.shadowRoot && el.shadowRoot.elementFromPoint) {
        const inner = el.shadowRoot.elementFromPoint(x - ox, y - oy)
        if (inner && inner !== el) { el = inner; continue }
      }
      if (el.tagName === 'IFRAME' || el.tagName === 'FRAME') {
        let inside = null
        try { inside = el.contentDocument } catch { inside = null }
        if (inside) {
          const r = el.getBoundingClientRect()
          ox += r.left + (el.clientLeft || 0)
          oy += r.top + (el.clientTop || 0)
          const inner = inside.elementFromPoint(x - ox, y - oy)
          if (inner) { el = inner; doc = inside; continue }
        }
      }
      break
    }
    if (!el) throw new Error(`Nothing on the page is at (${Math.round(x)}, ${Math.round(y)}) — it's outside the page; take a screenshot again.`)
    return { el, x: x - ox, y: y - oy }
  }

  /** What a person would say they clicked: the control around the element hit. */
  function controlOf(el) {
    for (let n = el, i = 0; n && i < 6; n = n.parentElement, i++) {
      if (n === document.body) break
      if (isInteractive(n, roleOf(n)) || n.tagName === 'A' || n.tagName === 'BUTTON' || n.tagName === 'LABEL') return n
    }
    return el
  }

  /** What an act points at: a point, or a ref / selector / text / role. */
  function targetOf({ ref = '', selector = '', text = '', role = '', nth = null, at = null } = {}) {
    if (at) {
      const hit = atPoint(Number(at.x), Number(at.y))
      const shown = controlOf(hit.el)
      return { el: hit.el, x: hit.x, y: hit.y,
        p: { x: Math.round(at.x), y: Math.round(at.y), what: describe(shown), ref: refOf(shown), covered: '', visible: true } }
    }
    const { el, note } = ref ? { el: byRef(ref), note: '' } : findOne({ selector, text, role, nth })
    const p = pointAt(el)
    if (note) p.note = note
    return { el, x: p.x, y: p.y, p }
  }

  function focusFrom(el) {
    for (let n = el; n && n !== document.documentElement; n = n.parentElement) {
      if (typeof n.focus === 'function' && (n.tabIndex >= 0 || n.isContentEditable)) { n.focus({ preventScroll: true }); return }
    }
  }

  let hovered = null   // where the pointer was last (hover), to leave it first

  function moveTo(el, x, y, init = {}) {
    const at = mouseInit(x, y, init)
    if (hovered && hovered !== el && hovered.isConnected) {
      hovered.dispatchEvent(new PointerEvent('pointerout', pointerInit(at)))
      hovered.dispatchEvent(new MouseEvent('mouseout', at))
      for (let n = hovered; n && !n.contains(el); n = n.parentElement) {
        n.dispatchEvent(new PointerEvent('pointerleave', { ...pointerInit(at), bubbles: false }))
        n.dispatchEvent(new MouseEvent('mouseleave', { ...at, bubbles: false }))
      }
    }
    if (hovered !== el) {
      el.dispatchEvent(new PointerEvent('pointerover', pointerInit(at)))
      el.dispatchEvent(new MouseEvent('mouseover', at))
      const entered = []
      for (let n = el; n && !(hovered && n.contains(hovered)); n = n.parentElement) entered.unshift(n)
      for (const n of entered) {
        n.dispatchEvent(new PointerEvent('pointerenter', { ...pointerInit(at), bubbles: false }))
        n.dispatchEvent(new MouseEvent('mouseenter', { ...at, bubbles: false }))
      }
    }
    el.dispatchEvent(new PointerEvent('pointermove', pointerInit(at)))
    el.dispatchEvent(new MouseEvent('mousemove', at))
    hovered = el
  }

  /** Click *el* (a ref, a selector, text, a role — or, Firefox, a point): pointer
   * and mouse events, then the click. button 'right' opens the page's own menu
   * (contextmenu), count 2 or 3 is a double or triple click, mods are keys held
   * (bits: 1 alt, 2 ctrl, 4 meta, 8 shift). A link clicked with the keys that
   * open it in a new tab (or the middle button), or a link that opens a new tab
   * itself (target=_blank — a browser blocks that from a script as a pop-up),
   * says so (open) instead of going there: the worker opens that tab. */
  function press({ button = 'left', count = 1, mods = 0, mac = false, ...how } = {}) {
    const { el, x, y, p } = targetOf(how)
    const shown = how.at ? controlOf(el) : el
    if (shown.disabled) throw new Error(`${describe(shown)} is disabled.`)
    const b = button === 'right' ? 2 : button === 'middle' ? 1 : 0
    const bits = b === 2 ? 2 : b === 1 ? 4 : 1
    moveTo(el, x, y, { mods })
    const link = el.closest ? el.closest('a[href]') : null
    const target = link ? (link.getAttribute('target') || link.ownerDocument.querySelector('base[target]')?.getAttribute('target') || '') : ''
    const newTab = !!link && (b === 1 || (b === 0 && (isMod(mods, mac ? 4 : 2) || isMod(mods, 8) || /^_blank$/i.test(target.trim()))))
    for (let i = 1; i <= Math.max(1, Math.min(3, Number(count) || 1)); i++) {
      const down = mouseInit(x, y, { button: b, buttons: bits, detail: i, mods })
      el.dispatchEvent(new PointerEvent('pointerdown', pointerInit(down)))
      const go = el.dispatchEvent(new MouseEvent('mousedown', down))
      if (go && i === 1 && b === 0) focusFrom(el)
      const up = mouseInit(x, y, { button: b, buttons: 0, detail: i, mods })
      el.dispatchEvent(new PointerEvent('pointerup', pointerInit(up)))
      el.dispatchEvent(new MouseEvent('mouseup', up))
      if (newTab && i === 1) {
        // The page's own handlers see the click; the link isn't followed here
        // (a listener after theirs cancels it) — unless they cancelled it, the
        // worker opens it in a new tab.
        const click = new MouseEvent(b === 0 ? 'click' : 'auxclick', up)
        let pageTook = false
        const hold = (e) => { pageTook = e.defaultPrevented; e.preventDefault() }
        window.addEventListener(click.type, hold)
        try { el.dispatchEvent(click) } finally { window.removeEventListener(click.type, hold) }
        if (!pageTook) p.open = link.href
      } else if (b === 0 && i === 1 && !mods) el.click()
      else if (b === 0) el.dispatchEvent(new MouseEvent('click', up))
      if (b === 0 && i === 2) el.dispatchEvent(new MouseEvent('dblclick', up))
    }
    if (b === 2) el.dispatchEvent(new MouseEvent('contextmenu', mouseInit(x, y, { button: 2, buttons: 0, detail: 1, mods })))
    // A double or triple click selects the word or the line, as it does for a person.
    if (b === 0 && count >= 2) selectAround(el, count >= 3)
    return p
  }

  function selectAround(el, whole) {
    try {
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') { if (whole) el.select(); return }
      const sel = el.ownerDocument.getSelection()
      if (!sel) return
      const range = el.ownerDocument.createRange()
      range.selectNodeContents(whole ? (el.closest('p, li, td, th, h1, h2, h3, h4, h5, h6, div') || el) : el)
      sel.removeAllRanges()
      sel.addRange(range)
    } catch { /* nothing to select */ }
  }

  /** The pointer on *el* (a point, or a ref…): the events a page reacts to. */
  function hover(how = {}) {
    const { el, x, y, p } = targetOf(how)
    moveTo(el, x, y)
    return p
  }

  /** From a point to a point (or a ref…): the pointer pressed along the way,
   * and an HTML drag-and-drop where what's under the start can be dragged. */
  function drag({ from, ...to } = {}) {
    const src = atPoint(Number(from.x), Number(from.y))
    const end = targetOf(to)
    const dst = to.at ? end : { ...atPoint(end.x, end.y), p: end.p }
    moveTo(src.el, src.x, src.y)
    const start = mouseInit(src.x, src.y, { buttons: 1, detail: 1 })
    src.el.dispatchEvent(new PointerEvent('pointerdown', pointerInit(start)))
    src.el.dispatchEvent(new MouseEvent('mousedown', start))
    const steps = 10
    for (let i = 1; i <= steps; i++) {
      const x = src.x + ((dst.x - src.x) * i) / steps
      const y = src.y + ((dst.y - src.y) * i) / steps
      const under = document.elementFromPoint(x, y) || src.el
      const move = mouseInit(x, y, { buttons: 1 })
      under.dispatchEvent(new PointerEvent('pointermove', pointerInit(move)))
      under.dispatchEvent(new MouseEvent('mousemove', move))
    }
    let note = ''
    const source = src.el.closest ? src.el.closest('[draggable="true"]') : null
    if (source) {
      const dt = new DataTransfer()
      const at = (x, y) => ({ ...mouseInit(x, y, { buttons: 1 }), dataTransfer: dt })
      if (source.dispatchEvent(new DragEvent('dragstart', at(src.x, src.y)))) {
        source.dispatchEvent(new DragEvent('drag', at(dst.x, dst.y)))
        dst.el.dispatchEvent(new DragEvent('dragenter', at(dst.x, dst.y)))
        const over = dst.el.dispatchEvent(new DragEvent('dragover', at(dst.x, dst.y)))
        // A drop target says so by cancelling dragover.
        if (!over) dst.el.dispatchEvent(new DragEvent('drop', at(dst.x, dst.y)))
        source.dispatchEvent(new DragEvent('dragend', at(dst.x, dst.y)))
        note = over ? "What's under the end didn't take the drop (it isn't a drop target)." : ''
      }
    }
    const done = mouseInit(dst.x, dst.y, { detail: 1 })
    dst.el.dispatchEvent(new PointerEvent('pointerup', pointerInit(done)))
    dst.el.dispatchEvent(new MouseEvent('mouseup', done))
    hovered = dst.el
    return { what: dst.p.what, ref: dst.p.ref, note }
  }

  function deepActive() {
    let el = document.activeElement
    for (;;) {
      if (el && el.shadowRoot && el.shadowRoot.activeElement) { el = el.shadowRoot.activeElement; continue }
      if (el && (el.tagName === 'IFRAME' || el.tagName === 'FRAME')) {
        let inner = null
        try { inner = el.contentDocument && el.contentDocument.activeElement } catch { inner = null }
        if (inner && inner !== el.contentDocument.body) { el = inner; continue }
      }
      return el && el !== document.documentElement ? el : document.body
    }
  }

  function editable(el) {
    if (!el) return false
    if (el.isContentEditable) return true
    if (el.tagName === 'TEXTAREA') return !el.readOnly && !el.disabled
    if (el.tagName === 'INPUT') return !el.readOnly && !el.disabled && TYPED_KINDS.has((el.type || '').toLowerCase())
    return false
  }

  /** *text* into the field that has the keyboard: as an editing command (pages see input), else as a page would set it. */
  function insertText(el, text) {
    const doc = el.ownerDocument
    const before = el.isContentEditable ? el.innerText : el.value
    let done = false
    try { done = doc.execCommand('insertText', false, text) } catch { done = false }
    const now = el.isContentEditable ? el.innerText : el.value
    if ((!done || now === before) && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA')) {
      const start = el.selectionStart ?? el.value.length
      const end = el.selectionEnd ?? el.value.length
      const proto = el.tagName === 'INPUT' ? HTMLInputElement.prototype : HTMLTextAreaElement.prototype
      let value = el.value
      try { value = el.value.slice(0, start) + text + el.value.slice(end) } catch { value = el.value + text }
      Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value)
      try { el.setSelectionRange(start + text.length, start + text.length) } catch { /* no caret */ }
      fire(el, 'input', text)
      return false
    }
    return true
  }

  function keyInit(key, code, keyCode, mods) {
    return { key, code, keyCode, which: keyCode, bubbles: true, cancelable: true, composed: true,
      altKey: isMod(mods, 1), ctrlKey: isMod(mods, 2), metaKey: isMod(mods, 4), shiftKey: isMod(mods, 8) }
  }

  function codeOf(ch) {
    if (/^[a-z]$/i.test(ch)) return [`Key${ch.toUpperCase()}`, ch.toUpperCase().charCodeAt(0)]
    if (/^[0-9]$/.test(ch)) return [`Digit${ch}`, ch.charCodeAt(0)]
    if (ch === ' ') return ['Space', 32]
    return ['', 0]
  }

  function focusables() {
    const all = Array.from(document.querySelectorAll('a[href], area[href], button, input:not([type="hidden"]), select, textarea, iframe, [tabindex], [contenteditable=""], [contenteditable="true"]'))
      .filter((el) => !el.disabled && el.tabIndex >= 0 && shown(el))
    const first = all.filter((el) => el.tabIndex > 0).sort((a, b) => a.tabIndex - b.tabIndex)
    return [...first, ...all.filter((el) => el.tabIndex === 0)]
  }

  /** What a key does when the page lets it (keydown not cancelled). */
  function keyDoes(el, { key, text, mods, mac }) {
    const doc = el.ownerDocument
    const cmd = isMod(mods, mac ? 4 : 2)
    const field = editable(el)
    if (cmd && !isMod(mods, 1)) {
      const k = key.toLowerCase()
      if (k === 'a') {
        if (field) { if (el.select) el.select(); else doc.execCommand('selectAll') } else doc.getSelection()?.selectAllChildren(doc.body)
      } else if (k === 'c' || k === 'x') {
        try { doc.execCommand(k === 'c' ? 'copy' : 'cut') } catch { /* needs the person's gesture */ }
      } else if (k === 'v') {
        return "Pasting needs the clipboard, which page events can't reach — type the text instead."
      } else if (k === 'z') {
        doc.execCommand(isMod(mods, 8) ? 'redo' : 'undo')
      } else if (k === 'y' && !mac) {
        doc.execCommand('redo')
      }
      return ''
    }
    if (text && !isMod(mods, 2) && !isMod(mods, 4)) {
      el.dispatchEvent(new KeyboardEvent('keypress', { ...keyInit(key, '', text.charCodeAt(0), mods), charCode: text.charCodeAt(0) }))
      if (field) insertText(el, text === '\r' ? '\n' : text)
      else if (text === ' ') {
        if (/^(BUTTON|SUMMARY)$/.test(el.tagName) || (el.tagName === 'INPUT' && /^(checkbox|radio|button|submit|reset)$/.test(el.type)) ||
            ['button', 'checkbox', 'radio', 'switch', 'menuitem', 'tab', 'option'].includes(roleOf(el))) el.click()
        else window.scrollBy({ top: (isMod(mods, 8) ? -1 : 1) * innerHeight * 0.875, behavior: 'instant' })
      } else if (text === '\r') {
        return keyDoes(el, { key: 'Enter', text: '', mods, mac })
      }
      return ''
    }
    const sel = doc.getSelection()
    const caret = (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') && typeof el.selectionStart === 'number'
    switch (key) {
      case 'Enter': {
        if (field && (el.tagName === 'TEXTAREA' || el.isContentEditable)) { insertText(el, '\n'); return '' }
        if (el.tagName === 'INPUT' && el.form) {
          // Enter in a form's field submits it, as with the form's own button.
          const button = el.form.querySelector('button:not([type]), button[type="submit"], input[type="submit"], input[type="image"]')
          if (button && !button.disabled) button.click()
          else if (el.form.requestSubmit) el.form.requestSubmit()
          return ''
        }
        if (/^(A|BUTTON|SUMMARY)$/.test(el.tagName) || ['button', 'link', 'menuitem', 'tab', 'option', 'treeitem'].includes(roleOf(el))) el.click()
        return ''
      }
      case 'Tab': {
        const list = focusables()
        if (!list.length) return ''
        const i = list.indexOf(el)
        const next = list[(i < 0 ? (isMod(mods, 8) ? list.length - 1 : 0) : i + (isMod(mods, 8) ? -1 : 1) + list.length) % list.length]
        next.focus()
        return ''
      }
      case 'Backspace':
      case 'Delete':
        if (field) doc.execCommand(key === 'Backspace' ? 'delete' : 'forwardDelete')
        return ''
      case 'ArrowLeft':
      case 'ArrowRight':
      case 'ArrowUp':
      case 'ArrowDown': {
        const back = key === 'ArrowLeft' || key === 'ArrowUp'
        if (el.tagName === 'SELECT') {
          const i = Math.min(Math.max(el.selectedIndex + (back ? -1 : 1), 0), el.options.length - 1)
          if (i !== el.selectedIndex) { el.selectedIndex = i; fire(el, 'input'); fire(el, 'change') }
          return ''
        }
        if (caret && (key === 'ArrowLeft' || key === 'ArrowRight' || el.tagName === 'INPUT')) {
          const at = back ? (key === 'ArrowUp' ? 0 : Math.max(0, el.selectionStart - 1)) : (key === 'ArrowDown' ? el.value.length : Math.min(el.value.length, el.selectionEnd + 1))
          try { el.setSelectionRange(isMod(mods, 8) ? Math.min(at, el.selectionStart) : at, isMod(mods, 8) ? Math.max(at, el.selectionEnd) : at) } catch { /* no caret */ }
          return ''
        }
        if (field && sel && sel.modify) {
          sel.modify(isMod(mods, 8) ? 'extend' : 'move', back ? 'backward' : 'forward', key === 'ArrowUp' || key === 'ArrowDown' ? 'line' : isMod(mods, 1) ? 'word' : 'character')
          return ''
        }
        if (key === 'ArrowUp' || key === 'ArrowDown') window.scrollBy({ top: back ? -40 : 40, behavior: 'instant' })
        else window.scrollBy({ left: back ? -40 : 40, behavior: 'instant' })
        return ''
      }
      case 'Home':
      case 'End':
        if (caret) { const at = key === 'Home' ? 0 : el.value.length; try { el.setSelectionRange(at, at) } catch { /* no caret */ } return '' }
        if (!field) window.scrollTo({ top: key === 'Home' ? 0 : document.documentElement.scrollHeight, behavior: 'instant' })
        return ''
      case 'PageUp':
      case 'PageDown':
        if (!field) window.scrollBy({ top: (key === 'PageUp' ? -1 : 1) * innerHeight * 0.875, behavior: 'instant' })
        return ''
      default:
        return ''
    }
  }

  /** One key (or combination) on what has the keyboard: keydown, what it does, keyup. */
  function key({ key: name = '', code = '', keyCode = 0, text = '', mods = 0, mac = false } = {}) {
    const el = deepActive()
    const init = keyInit(name, code, keyCode, mods)
    const go = el.dispatchEvent(new KeyboardEvent('keydown', init))
    const note = go ? keyDoes(el, { key: name, text, mods, mac }) : ''
    deepActive().dispatchEvent(new KeyboardEvent('keyup', init))
    return { what: describe(el), note }
  }

  /** Type *value* into a field (a ref, a selector, or the one that has the
   * keyboard) as text input — with *keys*, each character with its key's
   * events (keydown, keypress, keyup), as typing does. */
  function typeIn({ ref = '', selector = '', nth = null, value = '', append = false, keys = false } = {}) {
    let el
    let note = ''
    if (ref) el = byRef(ref)
    else if (selector) ({ el, note } = findOne({ selector, nth }))
    else {
      el = deepActive()
      if (!el || el === document.body || el === document.documentElement) {
        throw new Error('Nothing on the page has the keyboard — say where to type: a ref (from read_page or find).')
      }
    }
    if (fieldKind({ ref: refOf(el) }) !== 'text') throw new Error(`${describe(el)} [${refOf(el)}] isn't a text field — find the field with read_page.`)
    if (el.disabled) throw new Error(`${describe(el)} is disabled.`)
    if (el.readOnly) throw new Error(`${describe(el)} is read-only.`)
    const doc = el.ownerDocument
    if (append) {
      el.focus()
      if (el.isContentEditable) {
        const range = doc.createRange()
        range.selectNodeContents(el)
        range.collapse(false)
        doc.getSelection().removeAllRanges()
        doc.getSelection().addRange(range)
      } else {
        try { el.setSelectionRange(el.value.length, el.value.length) } catch { /* a type without a caret */ }
      }
    } else {
      selectField({ ref: refOf(el) })
    }
    const text = String(value ?? '')
    if (keys && text && text.length <= 300) {
      // As typed: each character's keydown, keypress, the character, keyup.
      for (const ch of text) {
        // A line break goes in as text, never as an Enter (that could send or submit).
        if (ch === '\n') { insertText(el, ch); continue }
        const [code, keyCode] = codeOf(ch)
        const init = keyInit(ch, code, keyCode, /[A-Z]/.test(ch) ? 8 : 0)
        const go = el.dispatchEvent(new KeyboardEvent('keydown', init))
        if (go) {
          el.dispatchEvent(new KeyboardEvent('keypress', { ...init, charCode: ch.charCodeAt(0) }))
          insertText(el, ch)
        }
        el.dispatchEvent(new KeyboardEvent('keyup', init))
      }
      return { field: fieldInfo(el), what: describe(el), ref: refOf(el), note }
    }
    const before = el.isContentEditable ? el.innerText : el.value
    const done = text ? doc.execCommand('insertText', false, text) : doc.execCommand('delete')
    const now = el.isContentEditable ? el.innerText : el.value
    if ((!done || now === before) && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA')) {
      // A field that takes no editing commands (number, email…): set it as a page would.
      const proto = el.tagName === 'INPUT' ? HTMLInputElement.prototype : HTMLTextAreaElement.prototype
      Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, append ? el.value + text : text)
      fire(el, 'input', text)
      fire(el, 'change')
    }
    return { field: fieldInfo(el), what: describe(el), ref: refOf(el), note }
  }

  /** Scroll what's under *ref* — or under a point (Firefox; the wheel's event
   * goes there first, and a page that handles it itself keeps it) — or the
   * page, by dx, dy. */
  function wheel({ ref = '', at = null, dx = 0, dy = 0 } = {}) {
    let start = ref ? byRef(ref) : null
    if (at) {
      const hit = atPoint(Number(at.x), Number(at.y))
      start = hit.el
      const go = start.dispatchEvent(new WheelEvent('wheel', { ...mouseInit(hit.x, hit.y), deltaX: dx, deltaY: dy, deltaMode: 0 }))
      if (!go) return { ...info(), handled: true }
    }
    let box = null
    for (let n = start; n && n !== document.body && n !== document.documentElement; n = n.parentElement) {
      const st = styleOf(n)
      if (st && /(auto|scroll|overlay)/.test(st.overflowY + st.overflowX) && (n.scrollHeight > n.clientHeight || n.scrollWidth > n.clientWidth)) { box = n; break }
    }
    ;(box || window).scrollBy({ left: dx, top: dy, behavior: 'instant' })
    return info()
  }
  function scrollTo({ ref } = {}) {
    const el = byRef(ref)
    el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' })
    return `Scrolled to ${describe(el)} [${refOf(el)}]; the page is at ${Math.round(scrollY)} px.`
  }

  function truthy(v) {
    if (typeof v === 'boolean') return v
    return !['false', '0', 'no', 'off', 'unchecked', ''].includes(String(v).trim().toLowerCase())
  }

  function fire(el, kind, data) {
    const ev = kind === 'input'
      ? new InputEvent('input', { bubbles: true, composed: true, inputType: 'insertReplacementText', data: data ?? null })
      : new Event(kind, { bubbles: true, composed: true })
    el.dispatchEvent(ev)
  }

  /** Set a field to *value*: a text field, a select (by value or label), a checkbox or radio, a contenteditable. */
  function formInput({ ref, value } = {}) {
    const el = byRef(ref)
    const tag = el.tagName
    const role = roleOf(el)
    if (el.disabled) throw new Error(`${describe(el)} is disabled.`)
    if (tag === 'SELECT') {
      const want = Array.isArray(value) ? value.map((v) => oneLine(v).toLowerCase()) : [oneLine(value).toLowerCase()]
      const opts = Array.from(el.options)
      const pick = (w) => opts.find((o) => o.value.toLowerCase() === w) || opts.find((o) => oneLine(o.text).toLowerCase() === w)
        || opts.find((o) => oneLine(o.text).toLowerCase().includes(w))
      const chosen = want.map(pick).filter(Boolean)
      if (!chosen.length) throw new Error(`No option ${q(String(value))} — the options are: ${opts.slice(0, 30).map((o) => oneLine(o.text)).join(' | ')}`)
      el.focus()
      if (el.multiple) for (const o of opts) o.selected = chosen.includes(o)
      else el.value = chosen[0].value
      fire(el, 'input')
      fire(el, 'change')
      return `Picked ${chosen.map((o) => q(oneLine(o.text))).join(', ')} in ${describe(el)}.`
    }
    if (tag === 'INPUT' && (el.type === 'checkbox' || el.type === 'radio')) {
      const want = truthy(value)
      if (el.checked !== want) el.click()
      return `${describe(el)} is now ${el.checked ? 'checked' : 'unchecked'}.`
    }
    if (el.hasAttribute('aria-checked') && (role === 'checkbox' || role === 'switch' || role === 'radio' || role === 'menuitemcheckbox')) {
      const want = truthy(value)
      if ((el.getAttribute('aria-checked') === 'true') !== want) el.click()
      return `${describe(el)} is now ${el.getAttribute('aria-checked') === 'true' ? 'on' : 'off'}.`
    }
    if (tag === 'INPUT' && el.type === 'file') throw new Error('That is a file field: use upload_file with a path.')
    if (tag === 'INPUT' || tag === 'TEXTAREA') {
      if (el.readOnly) throw new Error(`${describe(el)} is read-only.`)
      const text = String(value ?? '')
      el.focus()
      el.value = text
      fire(el, 'input', text)
      fire(el, 'change')
      return el.type === 'password' ? `Filled ${describe(el)}.` : `${describe(el)} is now ${q(clip(el.value, 200))}.`
    }
    if (el.isContentEditable) {
      el.focus()
      const sel = el.ownerDocument.getSelection()
      const range = el.ownerDocument.createRange()
      range.selectNodeContents(el)
      sel.removeAllRanges()
      sel.addRange(range)
      el.ownerDocument.execCommand('insertText', false, String(value ?? ''))
      return `${describe(el)} now reads ${q(clip(oneLine(el.innerText), 200))}.`
    }
    throw new Error(`${describe(el)} [${refOf(el)}] isn't something to fill in — click it, or type after clicking.`)
  }

  /** Put a file the agent sent into a file field. */
  function upload({ ref, name = 'file', type = 'application/octet-stream', data = '' } = {}) {
    const el = byRef(ref)
    if (!(el.tagName === 'INPUT' && el.type === 'file')) throw new Error(`${describe(el)} isn't a file field (input type=file). Find the file field with read_page.`)
    const bin = atob(data)
    const bytes = new Uint8Array(bin.length)
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
    const dt = new DataTransfer()
    for (const f of Array.from(el.multiple ? el.files || [] : [])) dt.items.add(f)
    dt.items.add(new File([bytes], name, { type }))
    el.files = dt.files
    fire(el, 'input')
    fire(el, 'change')
    return `Put ${q(name)} (${bytes.length.toLocaleString()} bytes) in ${describe(el)}.`
  }

  const TYPED_KINDS = new Set(['text', 'search', 'email', 'url', 'tel', 'password', 'number', ''])

  /** 'text' when typing sets it (text fields, textareas, contenteditable); else 'other'. */
  function fieldKind({ ref } = {}) {
    const el = byRef(ref)
    if (el.tagName === 'TEXTAREA') return 'text'
    if (el.tagName === 'INPUT') return TYPED_KINDS.has((el.getAttribute('type') || '').toLowerCase()) || TYPED_KINDS.has(el.type) ? 'text' : 'other'
    if (el.isContentEditable) return 'text'
    return 'other'
  }

  /** Focus a field and select what's in it, so what's typed next replaces it. */
  function selectField({ ref } = {}) {
    const el = byRef(ref)
    el.focus()
    if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
      try { el.select() } catch { /* a type without selection */ }
      try { if (el.value && el.selectionStart === el.selectionEnd) el.ownerDocument.execCommand('selectAll') } catch { /* nothing to select */ }
      return true
    }
    if (el.isContentEditable) {
      const sel = el.ownerDocument.getSelection()
      const range = el.ownerDocument.createRange()
      range.selectNodeContents(el)
      sel.removeAllRanges()
      sel.addRange(range)
      return true
    }
    return false
  }

  function fieldInfo(el) {
    const role = roleOf(el)
    const out = { what: describe(el), ref: refOf(el) }
    if (el.tagName === 'INPUT' && (el.type === 'checkbox' || el.type === 'radio')) out.checked = el.checked
    else if (el.tagName === 'INPUT' && el.type === 'password') out.length = (el.value || '').length
    else if (el.tagName === 'SELECT') out.value = Array.from(el.selectedOptions || []).map((o) => oneLine(o.text)).join(', ')
    else if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') out.value = clip(el.value || '', 300)
    else if (el.isContentEditable) out.value = clip(oneLine(el.innerText), 300)
    else return null
    out.role = role
    return out
  }

  /** What a field holds now (a password: only how long it is). */
  function field({ ref } = {}) {
    return fieldInfo(byRef(ref))
  }

  /** The field that has the keyboard here, or {frame: true} when a frame has it. */
  function focused() {
    let el = document.activeElement
    while (el && el.shadowRoot && el.shadowRoot.activeElement) el = el.shadowRoot.activeElement
    if (!el || el === document.body || el === document.documentElement) return null
    if (el.tagName === 'IFRAME' || el.tagName === 'FRAME') {
      try {
        if (el.contentDocument) {
          let inner = el.contentDocument.activeElement
          while (inner && inner.shadowRoot && inner.shadowRoot.activeElement) inner = inner.shadowRoot.activeElement
          return inner && inner !== el.contentDocument.body ? fieldInfo(inner) : null
        }
      } catch { /* another site's frame */ }
      return { frame: true }
    }
    return fieldInfo(el)
  }

  function shown(el) {
    const st = styleOf(el)
    if (!st || st.display === 'none' || st.visibility === 'hidden') return false
    const r = el.getBoundingClientRect()
    return r.width > 0 && r.height > 0
  }

  /** What the page says is wrong now: fields marked invalid (and why), alerts, fields the browser rejects. */
  function problems() {
    const out = []
    const seen = new Set()
    const add = (t) => {
      t = clip(oneLine(t), 180)
      if (t && !seen.has(t)) { seen.add(t); out.push(t) }
    }
    for (const el of document.querySelectorAll('[aria-invalid="true"]')) {
      if (!shown(el)) continue
      const why = textOfIds(el, 'aria-errormessage') || textOfIds(el, 'aria-describedby') || el.validationMessage || 'marked invalid'
      add(`${describe(el)}: ${why}`)
    }
    for (const el of document.querySelectorAll('[role="alert"], [aria-live="assertive"]')) {
      const t = oneLine(el.innerText)
      if (t && t.length <= 300 && shown(el)) add(t)
    }
    for (const el of document.querySelectorAll('input, select, textarea')) {
      if (el.value && el.willValidate && el.validity && !el.validity.valid && shown(el)) add(`${describe(el)}: ${el.validationMessage}`)
    }
    return out.slice(0, 8)
  }

  function info() {
    return {
      url: location.href,
      title: oneLine(document.title),
      vw: innerWidth,
      vh: innerHeight,
      sx: Math.round(scrollX),
      sy: Math.round(scrollY),
      sh: Math.round(Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0)),
      dpr: devicePixelRatio || 1,
      ready: document.readyState,
    }
  }

  globalThis.__captainHands = { tree, find, point, pointBy, scrollTo, formInput, upload, info,
    fieldKind, selectField, field, focused, problems, press, typeIn, wheel, hover, drag, key }
})()
