"""Write the repo as text files a language model can read: llms.txt, llms-small.txt, llms-full.txt.

- llms.txt: an index in the llmstxt.org format, with a link to one Markdown file per page.
- llms-small.txt: the cheap one. Rules, one digest per lecture, every function signature,
  the cheat sheets and the glossary. Small enough to paste whole into a chat.
- llms-full.txt: every lecture (text and code, no outputs), every docs page and all library source.

MkDocs runs this file as a hook after every build (see `hooks:` in mkdocs.yml), so the
files are on the site and always match it. To write them to a folder yourself:

    python scripts/build_llms.py some_folder
"""

import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OPTIONAL_PAGES = {"setup.md", "further_reading.md", "ai_context.md"}  # listed last: a model can skip them
SMALL_PAGES = ("cheatsheets/", "glossary.md")  # docs pages copied whole into llms-small.txt
# A mkdocstrings line such as "::: systematic.ou", with any indented option lines under it.
DIRECTIVE = re.compile(r"^::: ([\w.]+)\n(?:[ \t]+.*\n?)*", re.MULTILINE)


def nav_pages(nav, section="Docs"):
    """Flatten the mkdocs nav into (section, title, path) rows, in the order of the site."""
    for item in nav:
        ((title, target),) = item.items()
        if isinstance(target, list):  # a section: its pages are one level down
            yield from nav_pages(target, title)
        else:
            yield section, title, target


def notebook_markdown(path):
    """A notebook as Markdown: text cells as they are, code cells fenced, outputs dropped."""
    parts = []
    for cell in json.loads(path.read_text())["cells"]:
        source = "".join(cell["source"]).strip()
        if cell["cell_type"] == "markdown":
            parts.append(source)
        elif cell["cell_type"] == "code" and source:
            parts.append(f"```python\n{source}\n```")
    return "\n\n".join(parts)


def module_file(dotted_name):
    """systematic.ou -> systematic/ou.py, and systematic.backtest -> systematic/backtest/__init__.py."""
    path = REPO / dotted_name.replace(".", "/")
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def api_markdown(page_text):
    """An API page with each '::: module' line replaced by that module's source code."""
    return DIRECTIVE.sub(lambda match: f"```python\n{module_file(match[1]).read_text().strip()}\n```\n", page_text)


def signature_lines(page_text):
    """One line per public function of the modules an API page lists: name, arguments, return type, summary."""
    lines = []
    for dotted_name in DIRECTIVE.findall(page_text):
        tree = ast.parse(module_file(dotted_name).read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")]
        if functions:
            lines.append(f"\n### {dotted_name}")
        for function in functions:
            summary = (ast.get_docstring(function) or " ").splitlines()[0]
            returns = f" -> {ast.unparse(function.returns)}" if function.returns else ""
            lines.append(f"- {function.name}({ast.unparse(function.args)}){returns}: {summary}")
    return lines


def build(nav, site_url, description, out_dir):
    """Write the three files and one Markdown file per page into out_dir."""
    out_dir = Path(out_dir)
    site_url = site_url.rstrip("/") + "/"
    header = f"# systematic\n\n> {description}"
    preamble = (REPO / "llms/preamble.md").read_text().strip()
    link_lists, digests, signatures, small_pages, full_pages = {}, [], [], [], []

    for section, title, target in nav_pages(nav):
        source = REPO / "docs" / target
        text = source.read_text()
        note = ""
        if target.endswith(".ipynb"):
            text = notebook_markdown(source)
            digest = REPO / "llms/digests" / f"{source.stem}.md"
            if digest.exists():  # a lecture with no digest yet is still linked and in the full file
                digests.append(digest.read_text().strip())
                covers = re.search(r"^Covers: (.+)$", digests[-1], re.MULTILINE)
                note = f": {covers[1]}" if covers else ""
        elif target.startswith("api/"):
            signatures += signature_lines(text)
            text = api_markdown(text)
        elif target.startswith(SMALL_PAGES):
            small_pages.append(text.strip())

        page = Path(target).with_suffix(".md")  # the per-page file the index links to
        (out_dir / page).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / page).write_text(text)
        section = "Optional" if target in OPTIONAL_PAGES else section
        link_lists.setdefault(section, []).append(f"- [{title}]({site_url}{page.as_posix()}){note}")
        full_pages.append(f"---\nPage: {title}\n\n{text.strip()}")

    link_lists["Optional"] = link_lists.pop("Optional", [])  # the spec puts this section last
    index = [
        header,
        "A Python library and lecture course for statistical arbitrage, written for traders who are new to coding. "
        f"Two longer files hold the content itself: [llms-small.txt]({site_url}llms-small.txt) is the rules, "
        "a digest of every lecture and every function signature in one short file, and "
        f"[llms-full.txt]({site_url}llms-full.txt) is every lecture, docs page and source file in full.",
    ]
    index += [f"## {section}\n\n" + "\n".join(links) for section, links in link_lists.items() if links]
    small = [header, preamble, "# Lecture digests", *digests, "# Function index", "\n".join(signatures).strip(), *small_pages]

    (out_dir / "llms.txt").write_text("\n\n".join(index) + "\n")
    (out_dir / "llms-small.txt").write_text("\n\n".join(small) + "\n")
    (out_dir / "llms-full.txt").write_text("\n\n".join([header, preamble, *full_pages]) + "\n")


def on_post_build(config, **kwargs):
    """The MkDocs hook: runs after the site is built and adds the files to it."""
    build(config["nav"], config["site_url"], config["site_description"], config["site_dir"])


if __name__ == "__main__":
    import yaml  # installed with mkdocs

    settings = yaml.safe_load((REPO / "mkdocs.yml").read_text())
    build(settings["nav"], settings["site_url"], settings["site_description"], sys.argv[1])
