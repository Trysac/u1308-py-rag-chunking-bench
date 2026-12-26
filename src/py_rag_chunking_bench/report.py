"""Report rendering: Markdown table and SVG chart."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape

from .benchmark import StrategyMetrics
from .errors import ReportError

_WIDTH, _HEIGHT = 800, 400
_LEFT, _TOP, _PLOT_WIDTH, _PLOT_HEIGHT = 60, 60, 720, 290
_SERIES = (("recall@1", "#1f77b4"), ("recall@5", "#ff7f0e"))


def metrics_to_markdown(metrics: Sequence[StrategyMetrics]) -> str:
    """Render ``metrics`` as a Keep-a-Changelog-friendly Markdown table."""
    if not metrics:
        raise ReportError("metrics must not be empty")
    lines = [
        "| Strategy | recall@1 | recall@5 | Chunks | Tokens |",
        "| --- | --- | --- | --- | --- |",
    ]
    for metric in metrics:
        lines.append(
            f"| {metric.strategy} | {metric.recall_at_1:.3f}"
            f" | {metric.recall_at_5:.3f} | {metric.chunks} | {metric.tokens} |"
        )
    return "\n".join(lines) + "\n"


def _text(x: float, y: float, text: str, anchor: str = "middle", size: int = 13) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}">'
        f"{escape(text)}</text>"
    )


def render_chart(metrics: Sequence[StrategyMetrics], path: Path | str) -> None:
    """Write a grouped bar chart of recall@1 and recall@5 to ``path``, as an SVG file.

    The same metrics always give the same bytes.

    Raises:
        ReportError: if ``metrics`` is empty.
    """
    if not metrics:
        raise ReportError("metrics must not be empty")
    base = _TOP + _PLOT_HEIGHT
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {_HEIGHT}"'
        ' font-family="sans-serif" role="img" aria-label="RAG chunking benchmark">',
        f'<rect width="{_WIDTH}" height="{_HEIGHT}" fill="#fff"/>',
        _text(_WIDTH / 2, 24, "RAG chunking benchmark", size=16),
    ]
    for index, (label, color) in enumerate(_SERIES):
        left = _LEFT + index * 100
        parts.append(f'<rect x="{left}" y="36" width="12" height="12" fill="{color}"/>')
        parts.append(_text(left + 18, 47, label, "start"))
    for tick in range(6):
        y = base - _PLOT_HEIGHT * tick / 5
        parts.append(f'<path d="M{_LEFT} {y:.1f}h{_PLOT_WIDTH}" stroke="#ccc"/>')
        parts.append(_text(_LEFT - 8, y + 4, f"{tick / 5:.1f}", "end"))
    slot = _PLOT_WIDTH / len(metrics)
    bar = slot * 0.35
    for index, metric in enumerate(metrics):
        center = _LEFT + slot * (index + 0.5)
        parts.append(_text(center, base + 22, metric.strategy))
        values = (metric.recall_at_1, metric.recall_at_5)
        for side, (value, (_, color)) in enumerate(zip(values, _SERIES, strict=True)):
            x = center + (side - 1) * bar
            height = _PLOT_HEIGHT * value
            parts.append(
                f'<rect x="{x:.1f}" y="{base - height:.1f}" width="{bar:.1f}"'
                f' height="{height:.1f}" fill="{color}"/>'
            )
            parts.append(_text(x + bar / 2, base - height - 4, f"{value:.2f}", size=11))
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")
