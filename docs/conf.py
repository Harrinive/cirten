"""Sphinx configuration for ``cirten``."""

from __future__ import annotations

import os
import sys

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
html_static_path = ["_static"]
html_extra_path = ["CNAME"]
html_css_files = ["custom.css"]
pygments_style = "lovelace"
pygments_style_dark = "github-dark"
html_permalinks_icon = "<span>#</span>"
html_theme_options = {
    "show_prev_next": True,
    "show_scrolltop": True,
    "show_breadcrumbs": True,
}
exclude_patterns = ["_build"]
