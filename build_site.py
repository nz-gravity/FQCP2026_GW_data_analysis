"""Render the executed notebooks staged by scripts/prepush_course.sh."""

from pathlib import Path
import re
import shutil
import subprocess

import nbformat

ROOT = Path(__file__).resolve().parent
HTML = ROOT / "_build" / "html"
RAW = "https://raw.githubusercontent.com/nz-gravity/FQCP2026_GW_data_analysis/assets/"
COURSE_IMAGE = re.compile(
    r'(<img\b[^>]*?\bsrc=")' + re.escape(RAW) + r'((?:expected/)?[\w-]+\.(?:png|gif))"'
)


def animation_count(html):
    """Matplotlib HTML5 video or the notebooks' JSHTML fallback without ffmpeg."""
    return html.count('src="data:video/mp4;base64,') + html.count(
        'frames[0] = "data:image/'
    )


def media_counts(path):
    """Catch stripped builds before Sphinx overwrites a working preview."""
    plots = movies = 0
    for cell in nbformat.read(path, as_version=4).cells:
        if cell.cell_type != "code":
            continue
        data = [output.get("data", {}) for output in cell.outputs]
        images = sum("image/png" in item for item in data)
        if cell.metadata.get("fqcp_figure") and not images:
            raise SystemExit(
                f"{path.name}: missing plot; run bash scripts/prepush_course.sh"
            )
        plots += images
        if re.search(r"^show_animation\(", cell.source, re.MULTILINE):
            if not any(animation_count(item.get("text/html", "")) for item in data):
                raise SystemExit(
                    f"{path.name}: missing animation; check ffmpeg and run bash scripts/prepush_course.sh"
                )
            movies += 1
    return plots, movies


def local_image(match):
    """Bundle only referenced explainers and extracted figures, not the data directory."""
    prefix, name = match.groups()
    target = HTML / "_images" / "course" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "assets" / name, target)
    return f'{prefix}../_images/course/{name}"'


def prepare_page(page, plots, movies):
    text = page.read_text(encoding="utf-8")
    if text.count('src="../_images/') < plots or animation_count(text) != movies:
        raise SystemExit(f"{page.name}: expected {plots} plots and {movies} animations")
    text = COURSE_IMAGE.sub(local_image, text)
    text = text.replace(
        "<video ", '<video muted playsinline style="max-width:100%;height:auto" '
    )
    page.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    pages = {
        HTML / "notebooks" / path.with_suffix(".html").name: media_counts(path)
        for path in sorted((ROOT / "notebooks").glob("*.ipynb"))
    }
    subprocess.run(
        ["jupyter-book", "build", str(ROOT), "--all", "--path-output", str(ROOT)],
        check=True,
    )
    for page, counts in pages.items():
        prepare_page(page, *counts)
