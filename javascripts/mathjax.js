// MathJax setup for the whole site.
// - Markdown pages: pymdownx.arithmatex wraps maths in \( \) / \[ \] inside
//   elements with class "arithmatex".
// - Notebook pages: mkdocs-jupyter leaves the notebook's $...$ and $$...$$ as
//   they are, inside the markdown cells (class "jp-RenderedMarkdown").
// - Sidebars (class "md-sidebar"): the table of contents repeats section
//   headings, and some headings contain maths.
// We hand MathJax exactly those containers, so a plain "$10" anywhere else on
// the site (glossary, docstrings) stays as text.
const MATH_CONTAINERS = ".arithmatex, .jp-RenderedMarkdown, .md-sidebar";

window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"], ["$", "$"]],
    displayMath: [["\\[", "\\]"], ["$$", "$$"]],
    processEscapes: true,       // lets notebooks write a literal dollar as \$
    processEnvironments: true
  },
  startup: {
    typeset: false,             // we choose what to typeset, see below
    pageReady() {
      return MathJax.startup.defaultPageReady().then(typesetMathContainers);
    }
  }
};

function typesetMathContainers() {
  const containers = [...document.querySelectorAll(MATH_CONTAINERS)];
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  return MathJax.typesetPromise(containers);
}

// Material swaps pages without a full reload, so typeset again after each one.
// (Before MathJax has finished loading, pageReady above handles the first page.)
document$.subscribe(() => {
  if (window.MathJax && MathJax.typesetPromise) typesetMathContainers();
});
