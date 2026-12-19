"""Capture the two README screenshots of the live viewer with headless Chromium (Playwright).

Run from the project root, in WSL. Playwright is NOT a project dependency (pyproject.toml / uv.lock stay unchanged):
    uv run --with playwright playwright install chromium --only-shell     # once: headless Chromium (~290 MB)
    uv run --with playwright python scripts/capture_screenshots.py

System packages Chromium needs on Ubuntu: libnss3, libnspr4, fonts-liberation, fonts-noto-color-emoji (emoji icons).

The script starts its OWN viewer (``streamlit run app/live_sim.py`` on port 8503, headless; it refuses to start if the
port is taken), sets layer, day and policies through the sidebar, presses Play, waits until "hour 24 / 24", checks the
"Savings (net cost)" card against the net cost computed here with the viewer's own code (``LiveEpisode``, split val,
start SoC 0.5, forecast noise from the config, seed 0) and, in Layer B, that the shield marker is on screen. It saves
docs/images/viewer_layer_{a,b}.png (viewport 1600x900, page content only, dark theme; shrunk below 500 KB if needed)
and stops only the viewer process it started. Images are real screenshots: never edited.

Days are chosen for illustration, not as a representative sample (2025-12-19):
- Layer A, 2025-11-25: the val day with the second-largest price spread, the first one (by spread) on which BC+PPO and
  SelfConsumption differ (on the largest-spread day, 2025-10-14, both play identically).
- Layer B, 2025-12-07: the largest-spread val day on which BC+PPO+Shield has positive net-cost savings over
  EV_SmartPV_dayplan AND the EV safety shield is active.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "docs" / "images"
PORT = 8503
VIEWPORT = {"width": 1600, "height": 900}
MAX_BYTES = 500_000
PLAY_TIMEOUT_MS = 240_000


@dataclass(frozen=True)
class Shot:
    layer: str
    day: dt.date
    policy: str
    compare: str
    filename: str
    expect_shield: bool = False


SHOTS = (
    Shot("A", dt.date(2025, 11, 25), "BC+PPO (150 ep, seed 0)", "SelfConsumption", "viewer_layer_a.png"),
    Shot("B", dt.date(2025, 12, 7), "BC+PPO+Shield (Layer B, seed 0)", "EV_SmartPV_dayplan", "viewer_layer_b.png", True),
)


def expected_result(shot: Shot) -> tuple[float, list[int]]:
    """(net-cost savings of ``policy`` vs ``compare`` in EUR, hours with a shield override) via the viewer's code."""
    from flexpilot.app_support import LiveEpisode, discover_policies, make_env
    from flexpilot.config import DEFAULT_CONFIG_PATH, load_config
    from flexpilot.data.splits import load_hourly

    cfg = load_config(DEFAULT_CONFIG_PATH.with_name("household_layer_b.yaml") if shot.layer == "B" else DEFAULT_CONFIG_PATH)
    df = load_hourly()
    policies = discover_policies(layer=shot.layer)
    eps = []
    for name in (shot.policy, shot.compare):
        ep = LiveEpisode(make_env(df, "val", cfg, forecast_noise=cfg.forecast_noise), policies[name].factory(cfg),
                         shot.day, 0.5, 0)  # fmt: skip
        while not ep.done:
            ep.step()
        eps.append(ep)
    shield = [int(r["hour"]) for r in eps[0].rows if r.get("shield_override")]
    return eps[1].net_cost - eps[0].net_cost, shield


def card_text(eur: float) -> str:
    """The value the Savings card shows for ``eur`` (same format as app/live_sim.py)."""
    return f"{eur:+.2f} €"


def shrink_png(path: Path, max_bytes: int = MAX_BYTES) -> None:
    """Keep the file below ``max_bytes``: lossless re-compression first, then proportional downscaling (no cropping)."""
    if path.stat().st_size <= max_bytes:
        return
    img = Image.open(path)
    img.load()
    scale = 1.0
    while True:
        out = img if scale == 1.0 else img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, format="PNG", optimize=True)
        if buf.tell() <= max_bytes or scale < 0.3:
            path.write_bytes(buf.getvalue())
            return
        scale *= 0.9


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_viewer(port: int, log: Path) -> subprocess.Popen[bytes]:
    if port_in_use(port):
        sys.exit(f"Port {port} is already in use; not touching that process. Free it or pass --port.")
    cmd = [sys.executable, "-m", "streamlit", "run", "app/live_sim.py", "--server.port", str(port),
           "--server.headless", "true", "--browser.gatherUsageStats", "false"]  # fmt: skip
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log.open("wb"), stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
                if r.read().strip() == b"ok":
                    return proc
        except OSError:
            pass
        if proc.poll() is not None:
            sys.exit(f"Viewer exited early, see {log}")
        time.sleep(1)
    stop_viewer(proc)
    sys.exit(f"Viewer did not become healthy on port {port}, see {log}")


def stop_viewer(proc: subprocess.Popen[bytes]) -> None:
    """Stop only the viewer this script started."""
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def wait_idle(page: object) -> None:
    """Wait until Streamlit has finished the current script run (status widget gone), then let plots settle."""
    page.wait_for_timeout(500)  # type: ignore[attr-defined]
    page.locator('[data-testid="stStatusWidget"]').wait_for(state="hidden", timeout=60_000)  # type: ignore[attr-defined]
    page.wait_for_timeout(1500)  # type: ignore[attr-defined]


def select(page: object, label: str, option: str) -> None:
    """Choose ``option`` by keyboard (focus the combobox, type the exact label, Enter); the caller checks the header."""
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label)  # type: ignore[attr-defined]
    box.get_by_role("combobox").focus()  # no mouse click: the sidebar header can overlay the widget
    page.keyboard.type(option, delay=20)  # type: ignore[attr-defined]
    page.get_by_role("option", name=option, exact=True).wait_for(timeout=10_000)  # type: ignore[attr-defined]
    page.keyboard.press("Enter")  # type: ignore[attr-defined]
    wait_idle(page)


def capture(shot: Shot, url: str, debug_dir: Path) -> dict[str, object]:
    from playwright.sync_api import expect, sync_playwright

    savings, shield_hours = expected_result(shot)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport=VIEWPORT, color_scheme="dark")
        try:
            page.goto(url, wait_until="domcontentloaded")
            page.get_by_role("button", name="Most interesting day").first.wait_for(timeout=120_000)
            wait_idle(page)
            radio = page.locator('[data-testid="stRadio"]').filter(has_text="Layer")
            radio.get_by_text(shot.layer, exact=True).click()
            expect(page.locator("section[data-testid='stSidebar']")).to_contain_text(
                "Layer B (battery + EV)" if shot.layer == "B" else "Layer A (home battery", timeout=60_000)  # fmt: skip
            wait_idle(page)
            # Date field (React Aria segments day.month.year, format DD.MM.YYYY): focus the day segment (no mouse click,
            # the sidebar header can overlay it), type the digits, then leave the widget so Streamlit commits the value.
            page.get_by_role("spinbutton", name="day, Day (Tag)").focus()
            page.keyboard.type(shot.day.strftime("%d%m%Y"), delay=80)
            page.locator(".fp-title").click()
            expect(page.locator(".fp-sub")).to_contain_text(f"{shot.day:%d %B %Y}", timeout=60_000)
            wait_idle(page)
            select(page, "Policy (Strategie)", shot.policy)
            select(page, "Compare with (Vergleich)", shot.compare)
            expect(page.locator(".fp-sub")).to_contain_text(f"{shot.policy} vs {shot.compare}", timeout=60_000)
            page.get_by_role("button", name="▶ Play").click()
            expect(page.locator(".fp-clock")).to_contain_text("hour 24 / 24", timeout=PLAY_TIMEOUT_MS)
            expect(page.locator(".fp-sub")).to_contain_text("day complete", timeout=60_000)
            wait_idle(page)
            page.mouse.move(VIEWPORT["width"] - 5, 5)  # no hover tooltip on a chart
            page.wait_for_timeout(500)
            shown = page.locator(".fp-kpi").filter(has_text="Savings (net cost)").locator(".v").inner_text().strip()
            if shown != card_text(savings):
                raise RuntimeError(f"Savings card shows {shown!r}, expected {card_text(savings)!r}")
            shield_on_screen = False
            for marker in page.locator(".js-plotly-plot text").filter(has_text="🛡").all():
                box = marker.bounding_box()
                shield_on_screen |= bool(box and 0 <= box["y"] <= VIEWPORT["height"] and 0 <= box["x"] <= VIEWPORT["width"])
            if shot.expect_shield and not (shield_hours and shield_on_screen):
                raise RuntimeError(f"Shield expected but not on screen (shield hours {shield_hours})")
            out = OUT_DIR / shot.filename
            out.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(out), full_page=False)
        except Exception:
            page.screenshot(path=str(debug_dir / f"debug_{shot.filename}"))
            raise
        finally:
            browser.close()
    raw = out.stat().st_size
    shrink_png(out)
    return {"file": out, "savings_card": shown, "expected": card_text(savings), "shield_hours": shield_hours,
            "shield_on_screen": shield_on_screen, "bytes_raw": raw, "bytes": out.stat().st_size}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT, help="port of the temporary viewer (default 8503)")
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="flexpilot_capture_"))
    proc = start_viewer(args.port, work / "streamlit.log")
    print(f"Temporary viewer pid {proc.pid} on port {args.port} (log {work / 'streamlit.log'})", flush=True)
    try:
        for shot in SHOTS:
            res = capture(shot, f"http://127.0.0.1:{args.port}", work)
            print(f"Layer {shot.layer} {shot.day}: {shot.policy} vs {shot.compare} | savings card {res['savings_card']} "
                  f"(expected {res['expected']}) | shield hours {res['shield_hours']} on screen {res['shield_on_screen']} | "
                  f"{res['file']} {res['bytes'] / 1024:.0f} KB (raw {res['bytes_raw'] / 1024:.0f} KB)", flush=True)  # fmt: skip
    finally:
        stop_viewer(proc)
        print(f"Stopped temporary viewer pid {proc.pid}", flush=True)


if __name__ == "__main__":
    main()
