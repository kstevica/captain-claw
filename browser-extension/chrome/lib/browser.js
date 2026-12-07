// Captain for Chrome — which browser this is, and the words for it.
//
// The same files run in Chrome (and Edge, Brave, Arc) and in Firefox: Firefox
// gets its own manifest (browser-extension/firefox/manifest.json) and nothing
// else of its own. What differs is decided here, once:
//
// - Firefox has no debugger API. An agent's tabs there are all "plain" tabs
//   (hands.js): the page helpers run through chrome.scripting, clicks, keys
//   and scrolling are made of page events, screenshots come from
//   tabs.captureTab, the network log from webRequest.
// - Its panel is a sidebar (sidebarAction), Chrome's a side panel.
// - It has no pageCapture: the whole page is kept as one .html file, not .mhtml.
//
// Nothing here touches the page or Flight Deck; tests load it in node, where
// it is Chrome (no `browser` global).

/** Firefox (runtime.getBrowserInfo is Firefox's own). */
export const FIREFOX = typeof globalThis.browser?.runtime?.getBrowserInfo === 'function'

/** Chrome's debugger API: real input, screenshots of tabs behind, the console and network log. */
export const HAS_DEBUGGER = typeof globalThis.chrome?.debugger?.attach === 'function'

/** "Chrome" or "Firefox", for the words in the panel and to agents. */
export const BROWSER = FIREFOX ? 'Firefox' : 'Chrome'

/** "Captain for Chrome" or "Captain for Firefox". */
export const PRODUCT = `Captain for ${BROWSER}`

/** Where the person manages extensions. */
export const EXTENSIONS_PAGE = FIREFOX ? 'about:addons' : 'chrome://extensions'

/** What the whole page is saved as: Chrome's .mhtml, or one .html file in Firefox. */
export const SNAPSHOT_EXT = FIREFOX ? 'html' : 'mhtml'
