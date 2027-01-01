
# Insert the hero image above the Quarto title block.
#
# Purpose:
#   1. Read the hero markup from templates/hero.html.
#   2. Insert it immediately before the Quarto title block.
#   3. Avoid duplicate insertion on subsequent runs.
#
# Auto-run during site rendering via _quarto.yml post-render.

from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent

html_file = PROJECT_ROOT / "docs" / "index.html"
hero_file = PROJECT_ROOT / "templates" / "hero.html"
image_file = PROJECT_ROOT / "images" / "titanic_hero_alt.png"

# Validate inputs.
for path in (html_file, hero_file, image_file):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

html = html_file.read_text(encoding="utf-8")
hero = hero_file.read_text(encoding="utf-8").strip()

# Insert hero image above the Quarto title block.
if "titanic_hero_alt.png" in html:
    print("Hero image already present; skipping insertion.")
else:
    pattern = (
        r'<header\b'
        r'(?=[^>]*\bid=["\']title-block-header["\'])'
        r'[^>]*>'
    )

    html, count = re.subn(
        pattern,
        lambda match: hero + "\n\n" + match.group(0),
        html,
        count=1,
    )

    if count != 1:
        raise RuntimeError(
            "Could not find Quarto title-block-header. "
            "Hero image was not inserted."
        )

    print("Inserted hero image above the title block.")

html_file.write_text(html, encoding="utf-8")
print(f"Updated: {html_file}")
