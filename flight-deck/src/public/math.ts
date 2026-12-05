// Loaded only when a reply has math (Markdown.tsx): KaTeX and its styles are
// a chunk of their own, never part of the page's first load.
import 'katex/dist/katex.min.css'

export { default as remarkMath } from 'remark-math'
export { default as rehypeKatex } from 'rehype-katex'
