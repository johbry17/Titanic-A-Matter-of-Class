#!/usr/bin/env python3
"""
convert_notebooks.py
--------------------
Convert both project notebooks to themed HTML using nbconvert.
Injects the Observatory notebook theme and a minimal site header/footer.

Usage (from project root, with dev conda environment active):
    python scripts/convert_notebooks.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
OUTPUT_DIR = ROOT / "docs" / "notebooks"
CSS_FILE = ROOT / "css" / "notebook-theme.css"

SITE_TITLE = "Titanic: A Matter of Class"
SITE_HOME = "../index.html"

NOTEBOOKS_TO_CONVERT = [
    {
        "input": "01_eda.ipynb",
        "output": "01_eda.html",
        "label": "EDA Notebook",
        "nav_links": [
            ("Home", "../index.html"),
            ("Modeling Notebook →", "02_modeling.html"),
        ],
    },
    {
        "input": "02_modeling.ipynb",
        "output": "02_modeling.html",
        "label": "Modeling Notebook",
        "nav_links": [
            ("Home", "../index.html"),
            ("← EDA Notebook", "01_eda.html"),
        ],
    },
]


def build_header(site_title: str, label: str, nav_links: list[tuple[str, str]]) -> str:
    links = " &nbsp;·&nbsp; ".join(
        f'<a href="{href}">{text}</a>' for text, href in nav_links
    )
    return f"""<div class="nb-site-header">
  <span class="nb-site-title">{site_title}</span>
  <span class="nb-nav-links">{links}</span>
</div>"""


def build_footer() -> str:
    return """<div class="nb-site-footer">
  <span>Data: <em>titanic3</em> · Vanderbilt Biostatistics / Kaggle</span>
  <span>
    &copy; <span id="nb-year"></span> Bryan C. Johns &nbsp;·&nbsp;
    <a href="https://informedwanderer.com">Portfolio</a> &nbsp;·&nbsp;
    <a href="https://github.com/johbry17/Titanic-A-Matter-of-Class">GitHub</a>
  </span>
</div>
<script>
  var el = document.getElementById("nb-year");
  if (el) el.textContent = new Date().getFullYear();
</script>"""


def convert_notebook(nb_config: dict, output_dir: Path, css_file: Path) -> bool:
    input_path = NOTEBOOKS / nb_config["input"]
    output_path = output_dir / nb_config["output"]

    print(f"\n  Converting {nb_config['input']} -> {output_path.name} ...")

    result = subprocess.run(
        [
            sys.executable, "-m", "nbconvert",
            "--to", "html",
            "--template", "lab",
            "--output-dir", str(output_dir),
            "--output", nb_config["output"],
            str(input_path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"  ERROR: {result.stderr}")
        return False

    html = output_path.read_text(encoding="utf-8")
    css_content = css_file.read_text(encoding="utf-8")

    header_html = build_header(SITE_TITLE, nb_config["label"], nb_config["nav_links"])
    footer_html = build_footer()

    css_injection = f"\n<style>\n{css_content}\n</style>\n"
    html = html.replace("</head>", f"{css_injection}</head>", 1)

    body_close_pos = html.find(">", html.find("<body"))
    if body_close_pos >= 0:
        html = html[: body_close_pos + 1] + "\n" + header_html + "\n" + html[body_close_pos + 1 :]

    html = html.replace("</body>", f"\n{footer_html}\n</body>", 1)

    output_path.write_text(html, encoding="utf-8")
    print(f"  Done: {output_path}")
    return True


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CSS_FILE.exists():
        print(f"ERROR: CSS file not found: {CSS_FILE}")
        sys.exit(1)

    success = True
    for nb in NOTEBOOKS_TO_CONVERT:
        ok = convert_notebook(nb, OUTPUT_DIR, CSS_FILE)
        if not ok:
            success = False

    if success:
        print("\nAll notebooks converted successfully.")
        print(f"Output: {OUTPUT_DIR}")
    else:
        print("\nSome conversions failed — check errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
