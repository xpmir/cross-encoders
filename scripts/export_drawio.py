#!/usr/bin/env python3
"""Render a .drawio diagram to a high-DPI PNG (or PDF) using headless Chromium
and Draw.io's official viewer-static.min.js (including MathJax math="1" support).

Usage:
    uv run --with playwright python scripts/export_drawio.py \
        .gemini/wiki/Assets/mice_v2_architecture.drawio \
        .gemini/wiki/Assets/mice_v2_architecture.png \
        --scale 3
"""

from __future__ import annotations

import argparse
import html
import http.server
import json
import logging
import socketserver
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_viewer_html(xml_content: str, padding: int) -> str:
    cfg = {
        "highlight": "#0000ff",
        "nav": False,
        "resize": True,
        "xml": xml_content,
    }
    data_attr = html.escape(json.dumps(cfg), quote=True)
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    html, body {{
      margin: 0;
      padding: {padding}px;
      background: #ffffff;
    }}
  </style>
</head>
<body>
  <div class="mxgraph" style="max-width:none;border:none;" data-mxgraph="{data_attr}"></div>
  <script src="https://viewer.diagrams.net/js/viewer-static.min.js"></script>
</body>
</html>
"""


def export_drawio(
    input_path: Path,
    output_path: Path,
    scale: float = 3.0,
    padding: int = 16,
    timeout_ms: int = 30000,
) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input .drawio file not found: {input_path}")

    xml_content = input_path.read_text(encoding="utf-8")
    has_math = 'math="1"' in xml_content
    html_bytes = build_viewer_html(xml_content, padding=padding).encode("utf-8")

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    server = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 2000, "height": 1600},
                device_scale_factor=scale,
            )
            page = context.new_page()

            page.on(
                "pageerror",
                lambda err: logger.warning("Browser pageerror: %s", err),
            )
            page.on(
                "requestfailed",
                lambda req: logger.warning(
                    "Network request failed: %s (%s)", req.url, req.failure
                ),
            )

            url = f"http://127.0.0.1:{port}/"
            logger.info("Loading %s in headless Chromium (scale=%.1fx)...", input_path.name, scale)
            page.goto(url, wait_until="networkidle", timeout=timeout_ms)

            # Wait for Draw.io viewer to mount the rendered SVG
            page.wait_for_function(
                """() => {
                    const svgs = [...document.querySelectorAll('svg')];
                    if (svgs.length === 0) return false;
                    return svgs.some(s => {
                        const r = s.getBoundingClientRect();
                        return r.width > 50 && r.height > 50;
                    });
                }""",
                timeout=timeout_ms,
            )

            # Wait for MathJax typesetting when math="1" is enabled
            if has_math:
                logger.info("Waiting for MathJax typesetting...")
                try:
                    page.wait_for_function(
                        """() => {
                            const hasMjx = document.querySelector('mjx-container, .MathJax, .MathJax_SVG') !== null
                                || document.querySelectorAll('svg').length > 1;
                            const hasRawDollars = document.body.textContent && document.body.textContent.includes('$$');
                            return hasMjx && !hasRawDollars;
                        }""",
                        timeout=timeout_ms,
                    )
                    # Let MathJax finish any final layout pass
                    page.wait_for_timeout(400)
                except Exception as exc:
                    logger.warning(
                        "MathJax readiness check timed out (%s); proceeding with current render.",
                        exc,
                    )
            else:
                page.wait_for_timeout(200)

            # Measure exact tight bounding box of the primary SVG
            bbox = page.evaluate(
                """() => {
                    const svgs = [...document.querySelectorAll('svg')];
                    svgs.sort((a, b) => {
                        const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
                        return (rb.width * rb.height) - (ra.width * ra.height);
                    });
                    const r = svgs[0].getBoundingClientRect();
                    return { x: r.x, y: r.y, width: r.width, height: r.height };
                }"""
            )
            logger.info(
                "Rendered SVG bbox: %.1f x %.1f px (at (%.1f, %.1f))",
                bbox["width"],
                bbox["height"],
                bbox["x"],
                bbox["y"],
            )

            # Ensure viewport fully contains the diagram + padding
            needed_w = int(bbox["x"] + bbox["width"] + padding * 2) + 20
            needed_h = int(bbox["y"] + bbox["height"] + padding * 2) + 20
            if needed_w > 2000 or needed_h > 1600:
                page.set_viewport_size({"width": max(2000, needed_w), "height": max(1600, needed_h)})
                page.wait_for_timeout(150)
                bbox = page.evaluate(
                    """() => {
                        const svgs = [...document.querySelectorAll('svg')];
                        svgs.sort((a, b) => {
                            const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
                            return (rb.width * rb.height) - (ra.width * ra.height);
                        });
                        const r = svgs[0].getBoundingClientRect();
                        return { x: r.x, y: r.y, width: r.width, height: r.height };
                    }"""
                )

            clip = {
                "x": max(0.0, bbox["x"] - padding),
                "y": max(0.0, bbox["y"] - padding),
                "width": bbox["width"] + padding * 2,
                "height": bbox["height"] + padding * 2,
            }

            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_path.suffix.lower() == ".pdf":
                page.pdf(
                    path=str(output_path),
                    width=f"{clip['width']}px",
                    height=f"{clip['height']}px",
                    print_background=True,
                )
            else:
                page.screenshot(path=str(output_path), clip=clip)

            browser.close()
            logger.info(
                "Exported %s (%d bytes)", output_path, output_path.stat().st_size
            )
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export .drawio diagram via headless Chromium.")
    parser.add_argument("input", type=Path, help="Input .drawio file")
    parser.add_argument("output", type=Path, help="Output .png or .pdf file")
    parser.add_argument("--scale", type=float, default=3.0, help="Device scale factor (default: 3.0)")
    parser.add_argument("--padding", type=int, default=16, help="Whitespace padding in px (default: 16)")
    parser.add_argument("--timeout", type=int, default=30000, help="Render timeout in ms (default: 30000)")
    args = parser.parse_args()
    export_drawio(args.input, args.output, scale=args.scale, padding=args.padding, timeout_ms=args.timeout)


if __name__ == "__main__":
    main()
