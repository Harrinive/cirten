"""Sphinx configuration for ``cirten``."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag
from pygments.formatters import HtmlFormatter

sys.path.insert(0, os.path.abspath(".."))

from cirten import __version__ as _cirten_version

project = "cirten"
author = "Danyang Chen"
copyright = "2026, Danyang Chen"
release = _cirten_version
version = ".".join(_cirten_version.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.mathjax",
    "numpydoc",
]

numpydoc_show_class_members = False
autosummary_generate = False
autodoc_member_order = "bysource"
html_theme = "sphinxawesome_theme"
html_title = "CirTeN"
html_baseurl = "https://cirten.dychen.net/"
templates_path = ["_templates"]
html_static_path = ["_static"]
html_extra_path = ["CNAME"]
html_favicon = "_static/favicon.svg"
html_css_files = ["custom.css"]
pygments_style = "lovelace"
# Do not set ``pygments_style_dark``: sphinxawesome_theme wraps it in
# ``@media (prefers-color-scheme: dark)`` (desyncing from the page's ``.dark``
# toggle) and Sphinx 9 also emits a 404 link to ``pygments_dark.css``. Instead,
# ``_install_class_scoped_dark_pygments`` appends ``github-dark`` scoped to ``.dark``.
_DARK_PYGMENTS_STYLE = "github-dark"
html_permalinks_icon = "<span>#</span>"
html_theme_options = {
    "show_prev_next": True,
    "show_scrolltop": True,
    "show_breadcrumbs": True,
    "awesome_headerlinks": True,
}
exclude_patterns = ["_build"]

_CHEVRON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
    'width="18px" height="18px" stroke="none" fill="currentColor" aria-hidden="true">'
    '<path d="M10 6L8.59 7.41 13.17 12l-4.58 4.59L10 18l6-6z"/></svg>'
)
_PLAIN_LINE_ID_RE = re.compile(r"^line-(\d+)$")


def _scope_css_to_dark(css: str) -> str:
    """Prefix every CSS rule selector with ``.dark``."""
    scoped: list[str] = []
    for line in css.splitlines():
        if "{" in line:
            selectors, rest = line.split("{", 1)
            prefixed = ", ".join(f".dark {s.strip()}" for s in selectors.split(",") if s.strip())
            scoped.append(f"{prefixed} {{{rest}")
        else:
            scoped.append(line)
    return "\n".join(scoped)


def _install_class_scoped_dark_pygments(app: Any) -> None:
    """Append ``.dark``-scoped Pygments CSS instead of ``prefers-color-scheme``."""
    builder = app.builder
    if builder is None or getattr(builder, "format", None) != "html":
        return

    original_create = builder.create_pygments_style_file

    def _create_pygments_with_dark_class() -> None:
        original_create()
        pygments_path = Path(builder.outdir) / "_static" / "pygments.css"
        if not pygments_path.exists():
            return
        dark_css = HtmlFormatter(style=_DARK_PYGMENTS_STYLE).get_style_defs(".highlight")
        scoped_dark_css = _scope_css_to_dark(dark_css)
        existing = pygments_path.read_text(encoding="utf-8")
        pygments_path.write_text(
            f"{existing}\n\n/* Dark mode (.dark) */\n{scoped_dark_css}\n", encoding="utf-8"
        )

    builder.create_pygments_style_file = _create_pygments_with_dark_class


def _fix_sidebar_nav(soup: BeautifulSoup) -> bool:
    """Un-nest chevron toggle buttons, prevent link-click flicker, and fix ``x-cloak``."""
    changed = False
    for li in soup.select("#left-sidebar li"):
        if li.find("div", class_="cirten-nav-row", recursive=False) is not None:
            continue
        link = li.find("a", recursive=False)
        if not isinstance(link, Tag):
            continue
        submenu = link.find_next_sibling("ul")
        if not isinstance(submenu, Tag):
            continue

        li_classes = list(li.get("class") or [])
        link_classes = list(link.get("class") or [])
        is_current_branch = "current" in li_classes
        is_current_page = "current" in link_classes or link.get("href") == "#"

        li["x-data"] = f"{{ expanded: {'true' if is_current_branch else 'false'} }}"
        submenu["x-show"] = "expanded"
        if is_current_branch:
            submenu.attrs.pop("x-cloak", None)
        else:
            submenu["x-cloak"] = ""

        nested_button = link.find("button")
        if isinstance(nested_button, Tag):
            nested_button.extract()

        label = link.get_text(" ", strip=True)
        button = soup.new_tag(
            "button",
            attrs={
                "type": "button",
                "class": "cirten-nav-toggle",
                "@click": "expanded = !expanded",
                ":aria-expanded": "expanded.toString()",
                "aria-label": f"Toggle {label} submenu",
            },
        )
        svg = BeautifulSoup(_CHEVRON_SVG, "html.parser").svg
        if svg is not None:
            button.append(svg)

        link["class"] = [c for c in link_classes if c not in {"expandable", "current"}]
        link.attrs.pop(":class", None)
        link.attrs.pop("@click", None)
        link.attrs.pop("@click.prevent", None)
        if link.get("href") == "#":
            # Already on this category page: toggle the submenu in place without jumping to top.
            link["@click.prevent"] = "expanded = !expanded"

        row_classes = ["cirten-nav-row"]
        if is_current_page:
            row_classes.append("current")
        row = soup.new_tag(
            "div", attrs={"class": row_classes, ":class": "{ 'expanded': expanded }"}
        )
        link.replace_with(row)
        row.append(link)
        row.append(button)
        changed = True
    return changed


def _wrap_tables(soup: BeautifulSoup) -> bool:
    """Wrap content tables in an ``overflow-x: auto`` container."""
    changed = False
    for table in soup.select("#content table"):
        parent = table.parent
        if isinstance(parent, Tag) and "cirten-table-wrap" in (parent.get("class") or []):
            continue
        wrapper = soup.new_tag("div", attrs={"class": "cirten-table-wrap"})
        table.wrap(wrapper)
        changed = True
    return changed


def _dedupe_code_line_ids(soup: BeautifulSoup) -> bool:
    """Give each code block unique ``line-*`` span IDs while keeping the ``line-`` prefix."""
    changed = False
    for block_idx, block in enumerate(soup.select("#content div.highlight"), start=1):
        if block_idx == 1:
            continue
        for span in block.select('span[id^="line-"]'):
            span_id = span.get("id")
            if isinstance(span_id, str):
                match = _PLAIN_LINE_ID_RE.match(span_id)
                if match:
                    span["id"] = f"line-{block_idx}-{match.group(1)}"
                    changed = True
    return changed


def _postprocess_html(app: Any, exc: Exception | None) -> None:
    """Apply idempotent HTML refinements across all generated docs pages."""
    if exc is not None or app.builder is None or getattr(app.builder, "format", None) != "html":
        return

    outdir = Path(app.builder.outdir)
    for html_file in sorted(outdir.rglob("*.html")):
        raw = html_file.read_text(encoding="utf-8")
        soup = BeautifulSoup(raw, "html.parser")
        changed = False
        changed |= _fix_sidebar_nav(soup)
        changed |= _wrap_tables(soup)
        changed |= _dedupe_code_line_ids(soup)
        if changed:
            html_file.write_text(str(soup), encoding="utf-8")


def setup(app: Any) -> dict[str, Any]:
    """Register CirTeN documentation hooks."""
    app.connect("builder-inited", _install_class_scoped_dark_pygments)
    app.connect("build-finished", _postprocess_html, priority=600)
    return {
        "version": _cirten_version,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
