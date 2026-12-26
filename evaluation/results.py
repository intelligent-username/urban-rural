"""Display scalar metrics and an optional confusion matrix."""

from collections.abc import Mapping, Sequence
from html import escape
from itertools import zip_longest

import numpy as np
from numpy.typing import ArrayLike


def _table(rows: list[list[str]], *, matrix: bool = False) -> list[str]:
    widths = [max(map(len, column)) for column in zip(*rows)]

    def border(left: str, joint: str, right: str) -> str:
        return left + joint.join("─" * (w + 2) for w in widths) + right

    lines = [border("┌", "┬", "┐")]
    for i, row in enumerate(rows):
        if i == 1 or (matrix and i > 1):
            lines.append(border("├", "┼", "┤"))
        cells = [row[0].ljust(widths[0])]
        for value, width in zip(row[1:], widths[1:]):
            cells.append(value.center(width) if matrix else value.rjust(width))
        lines.append("│ " + " │ ".join(cells) + " │")
    lines.append(border("└", "┴", "┘"))
    return lines


def _html_table(rows: list[list[str]]) -> str:
    """Shared borders stay connected regardless of the notebook font or line height."""
    html = ['<table style="border-collapse:collapse;border-spacing:0;margin:0;white-space:nowrap">']
    for i, row in enumerate(rows):
        html.append("<tr>")
        for j, value in enumerate(row):
            tag = "th" if i == 0 else "td"
            align = "left" if j == 0 else "center" if len(row) > 2 else "right"
            html.append(
                f'<{tag} style="border:1px solid currentColor;padding:5px 12px;'
                f'text-align:{align}">{escape(value)}</{tag}>'
            )
        html.append("</tr>")
    return "".join(html) + "</table>"


def display_results(
    results: Mapping[str, ArrayLike],
    labels: Sequence[str] | None = None,
    *,
    predictors: Sequence[str] | None = None,
    target: str | None = None,
) -> None:
    """Accept numeric metrics and an optional square count matrix in actual-by-predicted order."""
    metrics = [["Metric", "Value"]]
    for key, value in results.items():
        if key in ("accuracy", "loss", "confusion_matrix"):
            continue
        name = "F1 Score" if key == "f1" else key.replace("_", " ").capitalize()
        fmt = ".2%" if key in ("precision", "recall") else ".4f"
        metrics.append([name, format(float(value), fmt)])

    rows = []
    if "confusion_matrix" in results:
        counts = np.asarray(results["confusion_matrix"])
        if counts.ndim != 2 or not len(counts) or counts.shape[0] != counts.shape[1]:
            raise ValueError("confusion_matrix must be a nonempty square matrix")
        if labels is None:
            labels = ("Rural", "Urban") if len(counts) == 2 else list(map(str, range(len(counts))))
        if len(labels) != len(counts):
            raise ValueError("Supply one label per confusion matrix row")
        rows = [["", *[f"Predicted {label}" for label in labels]]]
        for label, row in zip(labels, counts):
            rows.append([f"Actual {label}", *[f"{count:,}" for count in row]])
    summary = []
    if "accuracy" in results:
        summary.append(f"Accuracy: {float(results['accuracy']):.2%}")
    if "loss" in results:
        summary.append(f"Final Loss: {float(results['loss']):.4f}")

    left = _table(metrics) if len(metrics) > 1 else []
    right = _table(rows, matrix=True) if rows else []
    width = len(left[0]) if left else 0
    gap = "   " if left and right else ""
    lines = [(a.ljust(width) + gap + b).rstrip() for a, b in zip_longest(left, right, fillvalue="")]
    details = ""
    text = [*summary, *lines]
    if predictors is not None and target is not None:
        names = "{" + ", ".join(predictors) + "}"
        text.insert(0, f"After using {names} to predict {target}")
        details = (
            '<details><summary style="cursor:pointer">Predictors and target</summary>'
            f'<p>After using <code>{escape(names)}</code> to predict <code>{escape(target)}</code></p>'
            '</details>'
        )

    from IPython import get_ipython
    if getattr(get_ipython(), "kernel", None) is None:
        print("\n".join(text))
        return

    from IPython.display import display
    tables = "".join(_html_table(table) for table in (metrics, rows) if len(table) > 1)
    html = (
        details + "<br>".join(summary)
        + '<div style="display:flex;align-items:flex-start;gap:20px;overflow-x:auto;margin-top:8px">'
        + tables + "</div>"
    )
    display({"text/html": html, "text/plain": "\n".join(text)}, raw=True)
