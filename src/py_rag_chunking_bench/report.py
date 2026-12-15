"""Report rendering: Markdown table and PNG chart."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .benchmark import StrategyMetrics
from .errors import ReportError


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


def render_chart(metrics: Sequence[StrategyMetrics], path: Path | str) -> None:
    """Render a grouped bar chart of recall@1 and recall@5 to ``path``.

    Uses matplotlib with the non-interactive ``Agg`` backend; no display and
    no network access are required.

    Raises:
        ReportError: if ``metrics`` is empty.
    """
    if not metrics:
        raise ReportError("metrics must not be empty")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    names = [metric.strategy for metric in metrics]
    positions = list(range(len(names)))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        [position - width / 2 for position in positions],
        [metric.recall_at_1 for metric in metrics],
        width,
        label="recall@1",
    )
    ax.bar(
        [position + width / 2 for position in positions],
        [metric.recall_at_5 for metric in metrics],
        width,
        label="recall@5",
    )
    ax.set_ylabel("recall")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(positions)
    ax.set_xticklabels(names)
    ax.set_title("RAG chunking benchmark")
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(path))
    plt.close(fig)
