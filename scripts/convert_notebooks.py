#!/usr/bin/env python3
"""
convert_notebooks.py
--------------------
Convert Titanic notebooks to styled HTML for the project website.
Injects the Observatory notebook theme and a minimal site header/footer.

Usage:
    python scripts/convert_notebooks.py
"""

from pathlib import Path
import sys

import nbformat
from nbconvert import HTMLExporter


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
OUTPUT_DIR = ROOT / "docs" / "notebooks"
CSS_FILE = ROOT / "css" / "notebook-theme.css"

FONT_AWESOME_LINK = (
    '<link rel="stylesheet" '
    'href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.7.2/css/all.min.css">'
)

SITE_TITLE = "Titanic: A Matter of Class"
SITE_AUTHOR = "Bryan C. Johns"
SITE_DESCRIPTION = (
    "A machine learning analysis of Titanic passenger survival, examining "
    "how sex, passenger class, fare, and family structure shaped survival probabilities."
)
FAVICON_PATH = "../images/favicon.ico"
PUBLICATION_URL = "https://johbry17.github.io/Titanic-A-Matter-of-Class/"
GITHUB_URL = "https://github.com/johbry17/Titanic-A-Matter-of-Class"

NOTEBOOKS = [
    {
        "input": "01_eda.ipynb",
        "output": "01_eda",
        "label": "Exploratory Data Analysis",
        "nav_links": [
            ("Home", "../index.html"),
            ("Modeling →", "02_modeling.html"),
        ],
    },
    {
        "input": "02_modeling.ipynb",
        "output": "02_modeling",
        "label": "Modeling & Evaluation",
        "nav_links": [
            ("Home", "../index.html"),
            ("← EDA", "01_eda.html"),
        ],
    },
]


def build_header(site_title: str, nav_links: list[tuple[str, str]]) -> str:
    left_link = next(
        ((text, href) for text, href in nav_links if text == "Home"),
        ("Home", "../index.html"),
    )

    right_links = [
        (text, href)
        for text, href in nav_links
        if text != "Home"
    ]

    links = "\n".join(
        f'<a href="{href}">{text}</a>'
        for text, href in right_links
    )

    return f"""
<header class="nb-site-header">
    <span class="nb-site-title">{site_title}</span>
    <div class="nb-header-left">
        <a href="{left_link[1]}">{left_link[0]}</a>
    </div>

    <nav class="nb-header-right" aria-label="Notebook navigation">
        {links}
        <a href="{GITHUB_URL}"
           class="nb-github-link"
           aria-label="GitHub repository"
           title="GitHub repository">
            <i class="fa-brands fa-github" aria-hidden="true"></i>
        </a>
    </nav>
</header>
"""


def build_footer() -> str:
    return """
<footer class="nb-site-footer">
    <span>Data: <em>titanic3</em> · Vanderbilt Biostatistics / Kaggle</span>
    <span>
        © <span id="current-year"></span> Bryan C. Johns
    </span>
    <span>
        <a href="https://informedwanderer.com">Portfolio</a> &nbsp;·&nbsp;
        <a href="https://github.com/johbry17/Titanic-A-Matter-of-Class">GitHub</a>
    </span>
</footer>

<script>
    document.getElementById("current-year").textContent =
        new Date().getFullYear();
</script>
"""


def build_metadata() -> str:
    """Build document metadata for standalone notebook HTML pages."""
    return f"""
<meta name="author" content="{SITE_AUTHOR}">
<meta name="description" content="{SITE_DESCRIPTION}">
<link rel="icon" href="{FAVICON_PATH}" type="image/x-icon">
<meta name="robots" content="index, follow">
"""


def convert_notebook(notebook_config, css_content):
    """Convert one notebook and inject the shared site header, CSS, and footer."""
    input_path = NOTEBOOK_DIR / notebook_config["input"]
    output_path = OUTPUT_DIR / f'{notebook_config["output"]}.html'

    if not input_path.exists():
        raise FileNotFoundError(f"Notebook not found: {input_path}")

    notebook = nbformat.read(input_path, as_version=4)

    exporter = HTMLExporter()
    exporter.template_name = "lab"
    exporter.embed_images = True

    html, _ = exporter.from_notebook_node(notebook)

    html = html.replace("<title>Notebook</title>", f"<title>{SITE_TITLE}</title>", 1,)
    metadata_injection = build_metadata()

    css_injection = f"\n{FONT_AWESOME_LINK}\n<style>\n{css_content}\n</style>\n"
    html = html.replace("</head>", f"{metadata_injection}\n{css_injection}\n</head>", 1)

    body_start = html.find("<body")
    if body_start >= 0:
        body_close = html.find(">", body_start)
        if body_close >= 0:
            header = build_header(SITE_TITLE, notebook_config["nav_links"])
            html = (
                html[:body_close + 1]
                + "\n"
                + header
                + "\n"
                + html[body_close + 1:]
            )

    html = html.replace(
        "</body>",
        f"\n{build_footer()}\n</body>",
        1,
    )

    output_path.write_text(html, encoding="utf-8")
    print(f"Created: {output_path.relative_to(ROOT)}")


def main():
    if not CSS_FILE.exists():
        raise FileNotFoundError(f"Notebook CSS not found: {CSS_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    css_content = CSS_FILE.read_text(encoding="utf-8")

    for notebook_config in NOTEBOOKS:
        convert_notebook(notebook_config, css_content)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)