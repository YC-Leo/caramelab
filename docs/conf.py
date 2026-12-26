"""Sphinx configuration for the caramelab documentation site."""
import caramelab

project = 'caramelab'
author = 'Yadong Chiang'
copyright = 'Yadong Chiang'
release = caramelab.__version__
version = release

extensions = ['sphinx.ext.autodoc', 'sphinx.ext.napoleon', 'sphinx.ext.viewcode', 'sphinx.ext.intersphinx', 'myst_parser']
source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}
exclude_patterns = ['_build']
myst_enable_extensions = ['colon_fence', 'dollarmath']
myst_heading_anchors = 3

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
autodoc_member_order = 'bysource'
autodoc_typehints = 'none'
autodoc_default_options = {}

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'pandas': ('https://pandas.pydata.org/docs', None),
    'numpy': ('https://numpy.org/doc/stable', None),
    'sklearn': ('https://scikit-learn.org/stable', None),
}

html_theme = 'pydata_sphinx_theme'
html_title = f'caramelab {release}'
html_theme_options = {
    'github_url': 'https://github.com/YC-Leo/caramelab',
    'navigation_with_keys': False,
    'show_toc_level': 2,
}
html_show_sourcelink = False
