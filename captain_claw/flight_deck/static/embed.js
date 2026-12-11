/* Captain: a public agent's chat bubble for someone else's website.
 *
 *   <script src="https://<deck>/a/<slug>/embed.js" async></script>
 *
 * Flight Deck serves this file per page (public_agent_routes.embed_script) with the page’s own
 * settings in place of the CONFIG marker: its address, name, colour and
 * picture. The bubble opens the page itself (/a/<slug>?embed=1) in a frame,
 * loaded only on the first open, so a visit to the host site costs nothing.
 *
 * Optional attributes on the script tag:
 *   data-position="left"        bubble on the left (default right)
 *   data-color="#0f766e"        bubble colour (default: the page's accent)
 *   data-greeting="Questions?"  a short note beside the bubble, once a session
 *   data-open="true"            open on load
 * And from the host page: window.CaptainAgent.open() / .close() / .toggle().
 *
 * Plain ES2017, no dependencies, everything inside a shadow root so the host
 * site's CSS can't reach it (and ours can't reach the host). */
(function () {
  "use strict";
  var CONFIG = /*__CAPTAIN_EMBED__*/ null;
  var script = document.currentScript;
  if (!CONFIG || !CONFIG.url) return;
  // The owner named the websites that may show it: elsewhere the browser
  // would refuse the frame (frame-ancestors), so no bubble at all.
  function siteAllowed(sites) {
    if (!sites || !sites.length) return true;
    var here = location.origin.toLowerCase();
    for (var i = 0; i < sites.length; i++) {
      var s = String(sites[i]).toLowerCase();
      if (s === here) return true;
      var star = s.indexOf("://*.");
      if (star > 0) {
        var scheme = s.slice(0, star + 3), tail = s.slice(star + 4);
        if (here.indexOf(scheme) === 0 && here.slice(scheme.length).length > tail.length &&
            here.slice(-tail.length) === tail) return true;
      }
    }
    return false;
  }
  if (!siteAllowed(CONFIG.sites)) {
    if (window.console) console.warn("Captain: this website isn't on the list of sites allowed to show " + (CONFIG.title || "this agent") + ".");
    return;
  }
  if (window.CaptainAgent) {
    if (window.console) console.warn("Captain: one agent bubble per page; this one is skipped.");
    return;
  }

  function attr(name) {
    return script && script.getAttribute ? (script.getAttribute("data-" + name) || "").trim() : "";
  }
  var HEX = /^#[0-9a-fA-F]{6}$/;
  var left = attr("position").toLowerCase() === "left";
  var color = HEX.test(attr("color")) ? attr("color") : (HEX.test(CONFIG.accent || "") ? CONFIG.accent : "#7c5cff");
  var greeting = attr("greeting").slice(0, 140);
  var title = String(CONFIG.title || "Chat").slice(0, 80);
  var origin = new URL(CONFIG.url).origin;
  var GREETED = "captain-embed-greeted:" + CONFIG.slug;

  var CHAT_ICON = '<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20.5l1.4-4.9A8 8 0 1 1 21 12z"/></svg>';
  var CLOSE_ICON = '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';

  var css = [
    ":host{all:initial}",
    "*{box-sizing:border-box}",
    ".wrap{position:fixed;bottom:20px;" + (left ? "left" : "right") + ":20px;z-index:2147483000;",
    "font:14px/1.4 system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}",
    ".btn{width:60px;height:60px;border-radius:50%;border:0;cursor:pointer;display:flex;align-items:center;",
    "justify-content:center;color:#fff;background:" + color + ";box-shadow:0 6px 24px rgba(0,0,0,.22);",
    "transition:transform .15s ease;padding:0;overflow:hidden;position:relative}",
    ".btn:hover{transform:scale(1.06)}",
    ".btn:focus-visible{outline:3px solid " + color + ";outline-offset:3px}",
    ".btn img{width:100%;height:100%;object-fit:cover}",
    ".btn .emoji{font-size:30px;line-height:1}",
    ".dot{position:absolute;top:4px;" + (left ? "left" : "right") + ":4px;width:14px;height:14px;border-radius:50%;",
    "background:#ef4444;border:2px solid #fff;display:none}",
    ".dot.on{display:block}",
    ".note{position:absolute;bottom:72px;" + (left ? "left" : "right") + ":0;width:max-content;max-width:min(260px,calc(100vw - 40px));padding:10px 32px 10px 14px;",
    "border-radius:14px;background:#fff;color:#1c1917;box-shadow:0 6px 24px rgba(0,0,0,.18);cursor:pointer;",
    "white-space:normal;animation:in .25s ease}",
    ".note button{position:absolute;top:6px;right:6px;border:0;background:none;color:#78716c;cursor:pointer;",
    "font-size:16px;line-height:1;padding:2px 4px}",
    ".panel{position:absolute;bottom:76px;" + (left ? "left" : "right") + ":0;width:400px;",
    "height:min(680px,calc(100vh - 120px));border-radius:16px;overflow:hidden;background:#fafaf9;",
    "box-shadow:0 12px 48px rgba(0,0,0,.28);display:none;animation:in .2s ease}",
    ".panel.on{display:block}",
    ".panel iframe{width:100%;height:100%;border:0;display:block;background:transparent}",
    "@keyframes in{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}",
    "@media (prefers-reduced-motion:reduce){.note,.panel{animation:none}.btn{transition:none}}",
    // A phone: the chat takes the whole screen; the page's own header has a
    // close button in a frame (embed=1), and the bubble hides behind it.
    "@media (max-width:640px){.panel{position:fixed;inset:0;width:auto;height:auto;border-radius:0}",
    ".wrap.open .btn{display:none}}"
  ].join("");

  var host = document.createElement("div");
  host.setAttribute("data-captain-agent", CONFIG.slug);
  var root = host.attachShadow ? host.attachShadow({ mode: "open" }) : host;
  var style = document.createElement("style");
  style.textContent = css;
  root.appendChild(style);

  var wrap = document.createElement("div");
  wrap.className = "wrap";
  var panel = document.createElement("div");
  panel.className = "panel";
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-label", title);
  var btn = document.createElement("button");
  btn.className = "btn";
  btn.type = "button";
  btn.setAttribute("aria-label", "Chat with " + title);
  btn.setAttribute("aria-expanded", "false");
  btn.title = title;
  var face = document.createElement("span");
  face.style.display = "contents";
  var dot = document.createElement("span");
  dot.className = "dot";
  btn.appendChild(face);
  btn.appendChild(dot);
  wrap.appendChild(panel);
  wrap.appendChild(btn);
  root.appendChild(wrap);

  function showFace(open) {
    if (open) { face.innerHTML = CLOSE_ICON; return; }
    face.textContent = "";
    if (CONFIG.picture && CONFIG.picture.image) {
      var img = document.createElement("img");
      img.alt = "";
      img.src = CONFIG.picture.image;
      img.onerror = function () { face.innerHTML = CHAT_ICON; };
      face.appendChild(img);
    } else if (CONFIG.picture && CONFIG.picture.emoji) {
      var e = document.createElement("span");
      e.className = "emoji";
      e.textContent = CONFIG.picture.emoji;
      face.appendChild(e);
    } else {
      face.innerHTML = CHAT_ICON;
    }
  }

  var frame = null;
  var isOpen = false;
  var note = null;

  function load() {
    if (frame) return;
    frame = document.createElement("iframe");
    frame.title = title;
    frame.src = CONFIG.url;
    // Files and photos come in through the page's own pickers. Extras the
    // page asks for: copying an answer, sharing a link, and — when its owner
    // turned voice on — the microphone for voice messages and sound for
    // answers read aloud (the browser still asks the visitor for the mic).
    frame.setAttribute("allow", "clipboard-write; web-share; microphone; autoplay");
    frame.setAttribute("referrerpolicy", "no-referrer");
    panel.appendChild(frame);
  }

  function dropNote() {
    if (note && note.parentNode) note.parentNode.removeChild(note);
    note = null;
  }

  function setOpen(open) {
    isOpen = !!open;
    if (isOpen) { load(); dropNote(); dot.classList.remove("on"); }
    panel.classList.toggle("on", isOpen);
    wrap.classList.toggle("open", isOpen);
    btn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    btn.setAttribute("aria-label", (isOpen ? "Close chat with " : "Chat with ") + title);
    showFace(isOpen);
  }

  btn.addEventListener("click", function () { setOpen(!isOpen); });
  btn.addEventListener("pointerenter", function () {
    // Warm the connection on the way to a click.
    if (frame || document.querySelector('link[data-captain-preconnect]')) return;
    var l = document.createElement("link");
    l.rel = "preconnect";
    l.href = origin;
    l.setAttribute("data-captain-preconnect", "");
    document.head.appendChild(l);
  }, { once: true });
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && isOpen) setOpen(false);
  });

  // The page in the frame talks back: its close button, and a reply that
  // arrived while the chat was closed.
  window.addEventListener("message", function (ev) {
    if (ev.origin !== origin || !frame || ev.source !== frame.contentWindow) return;
    var type = ev.data && ev.data.type;
    if (type === "captain:close") setOpen(false);
    else if (type === "captain:reply" && !isOpen) dot.classList.add("on");
  });

  function greet() {
    if (!greeting || isOpen) return;
    try { if (sessionStorage.getItem(GREETED)) return; sessionStorage.setItem(GREETED, "1"); } catch (e) { /* storage off */ }
    note = document.createElement("div");
    note.className = "note";
    note.textContent = greeting;
    var x = document.createElement("button");
    x.type = "button";
    x.setAttribute("aria-label", "Dismiss");
    x.textContent = "×";
    x.addEventListener("click", function (ev) { ev.stopPropagation(); dropNote(); });
    note.appendChild(x);
    note.addEventListener("click", function () { setOpen(true); });
    wrap.appendChild(note);
  }

  showFace(false);
  window.CaptainAgent = {
    open: function () { setOpen(true); },
    close: function () { setOpen(false); },
    toggle: function () { setOpen(!isOpen); }
  };

  function mount() {
    document.body.appendChild(host);
    if (attr("open") === "true") setOpen(true);
    else if (greeting) setTimeout(greet, 2500);
  }
  if (document.body) mount();
  else document.addEventListener("DOMContentLoaded", mount);
})();
