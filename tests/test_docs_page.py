"""Tests for the GitHub Pages project page docs/index.html (self-contained, numbers traceable to the reports)."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "index.html"
SOURCES = [ROOT / "results" / "final_test.md", ROOT / "README.md"]
FIGURES = ["final_test_layer_a.png", "final_test_layer_b.png", "forecast_noise_layer_a.png"]
SCREENSHOTS = ["viewer_layer_a.png", "viewer_layer_b.png"]
NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)*")


class PageParser(HTMLParser):
    """Collects visible text, image attributes, meta tags and external resource references."""

    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self.images: list[dict[str, str | None]] = []
        self.meta: dict[str, str] = {}
        self.resources: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag in ("style", "script"):
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag == "img":
            self.images.append(a)
        if tag == "meta":
            key = a.get("name") or a.get("property")
            if key and a.get("content") is not None:
                self.meta[key] = a["content"] or ""
        if tag in ("script", "link", "img", "iframe", "source", "video", "audio"):
            ref = a.get("src") or a.get("href")
            if ref:
                self.resources.append(ref)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("style", "script"):
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if not self._skip:
            self.text.append(data)


def numbers(text: str) -> set[str]:
    """Numeric tokens (with sign) after mapping the Unicode minus to ASCII."""
    return set(NUMBER.findall(text.replace("\u2212", "-")))


@pytest.fixture(scope="module")
def page() -> PageParser:
    parser = PageParser()
    parser.feed(PAGE.read_text(encoding="utf-8"))
    return parser


def test_every_number_comes_from_the_reports(page: PageParser) -> None:
    allowed: set[str] = set()
    for src in SOURCES:
        allowed |= numbers(src.read_text(encoding="utf-8"))
    shown = " ".join(page.text)
    shown += " " + " ".join(str(img.get("alt") or "") for img in page.images)
    shown += " " + " ".join(v for k, v in page.meta.items() if k == "description" or k.startswith("og:"))
    shown += " " + page.title
    missing = sorted(numbers(shown) - allowed)
    assert not missing, f"numbers on the page not found in final_test.md / README.md: {missing}"


def test_images_exist_have_alt_and_figures_are_small(page: PageParser) -> None:
    srcs = {img.get("src") for img in page.images}
    assert srcs == {f"images/{name}" for name in FIGURES + SCREENSHOTS}
    for img in page.images:
        assert (img.get("alt") or "").strip(), f"missing alt text: {img.get('src')}"
        assert (PAGE.parent / str(img["src"])).is_file()
    for name in FIGURES:
        assert (PAGE.parent / "images" / name).stat().st_size < 200 * 1024


def test_self_contained_and_meta_tags(page: PageParser) -> None:
    assert not [r for r in page.resources if re.match(r"^(https?:)?//", r)], "external resource on the page"
    assert page.title.strip()
    assert "width=device-width" in page.meta.get("viewport", "")
    for key in ("description", "og:title", "og:description"):
        assert page.meta.get(key, "").strip(), key
    assert "og:image" not in page.meta


def test_claims_stay_honest(page: PageParser) -> None:
    text = " ".join(page.text).lower()
    assert "dunkelflaute" not in PAGE.read_text(encoding="utf-8").lower()
    assert "does not beat mpc" in " ".join(text.split())
    assert "trained model weights are not included" in text
    assert "polyform strict 1.0.0" in text


def test_footer_has_copyright_and_licence_link() -> None:
    html = PAGE.read_text(encoding="utf-8")
    footer = html[html.index("<footer>") : html.index("</footer>")]
    assert "Copyright (c) 2026 Daneesh Walika" in footer
    assert 'href="https://github.com/daneeshwalika-hash/flexpilot/blob/main/LICENSE"' in footer


def test_readme_links_project_page() -> None:
    head = ROOT.joinpath("README.md").read_text(encoding="utf-8").splitlines()[:12]
    assert "Project page: https://daneeshwalika-hash.github.io/flexpilot/" in head
