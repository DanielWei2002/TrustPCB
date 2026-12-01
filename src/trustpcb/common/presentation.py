"""Presentation of supplied estimates for future TrustPCB reports. Author: DWSH."""

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure


@dataclass(frozen=True)
class SeriesStyle:
    label: str
    color: str
    marker: str
    line: str


# Keep method identities stable across figures and subsets.
STYLES = {
    "raw_confidence_risk": SeriesStyle("Raw confidence", "#0072B2", "o", "-"),
    "calibrated_confidence_risk": SeriesStyle("Calibrated confidence", "#A44200", "s", "--"),
    "class_consistency_risk": SeriesStyle("Class consistency", "#444444", "^", ":"),
    "localisation_stability_risk": SeriesStyle("Localisation stability", "#006D50", "D", "-."),
    "weighted_trustpcb_risk": SeriesStyle("Weighted TrustPCB", "#804080", "x", "-"),
}
PRECISION = {"precision": 3, "recall": 3, "auroc": 3, "auprc": 3, "aurc": 4,
             "ece": 4, "milliseconds_per_crop": 2, "budget_percent": 1}


def figure(xlabel, ylabel, *, title=None, size=(6.8, 4.3)):
    """Create one white, constrained-layout panel; dimensions are inches."""
    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    ax = fig.subplots()
    ax.set_facecolor("white")
    ax.set_xlabel(xlabel, fontsize=11, color="#222222")
    ax.set_ylabel(ylabel, fontsize=11, color="#222222")
    if title:
        ax.set_title(title, fontsize=12, color="#222222")
    ax.tick_params(labelsize=10, colors="#222222")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def plot_series(ax, x, y, style, *, kind="line", bounds=None, interval_label=None):
    """Plot supplied observations in order. Bounds are paired endpoints, not errors."""
    modes = {"line": "default", "risk_coverage": "steps-pre", "points": "default"}
    drawstyle = modes[kind]
    x, y = list(x), list(y)
    if len(x) != len(y):
        raise ValueError("x and y must have equal lengths")
    if bounds is not None:
        lower, upper = (list(side) for side in bounds)
        if not interval_label or len(lower) != len(x) or len(upper) != len(x):
            raise ValueError("Supply a named interval and two aligned endpoint sequences")
        for lo, hi in zip(lower, upper):
            if (lo is None) != (hi is None):
                raise ValueError("Supply both endpoints or neither")
            if lo is not None and not (isfinite(lo) and isfinite(hi) and lo <= hi):
                raise ValueError("Invalid interval endpoints")
    label = style.label if bounds is None else f"{style.label} ({interval_label})"
    ax.plot(x, y, label=label, color=style.color, marker=style.marker,
            markevery=max(1, len(x)//12) if kind != "points" else 1,
            linestyle="none" if kind == "points" else style.line, drawstyle=drawstyle)
    if bounds is not None:
        for pos, lo, hi in zip(x, lower, upper):
            if lo is not None:
                ax.vlines(pos, lo, hi, color=style.color, linewidth=1.4)


def reliability_axes(ax):
    """Add the ideal-calibration reference to a probability-scale panel."""
    ax.plot([0, 1], [0, 1], color="#555555", linestyle=":", label="Ideal calibration")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")


def export_report(destination, fig, rows, *, precision=None, labels=None, dpi=300):
    """Publish a new relative report directory with source/display CSV and PNG/PDF."""
    dest = Path(destination)
    if dest.is_absolute() or dest.drive or ".." in dest.parts or not dest.name:
        raise ValueError("Choose a relative report directory without parent traversal")
    if dest.exists():
        raise FileExistsError(dest)
    rows = list(rows)
    if not rows:
        raise ValueError("A report requires source rows")
    columns = list(rows[0])
    digits = {**PRECISION, **(precision or {})}
    labels = {k: v.label for k, v in STYLES.items()} | (labels or {})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        report = Path(temp) / "report"
        report.mkdir()
        for display in (False, True):
            path = report / ("table.csv" if display else "source.csv")
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, columns)
                writer.writeheader()
                for row in rows:
                    if row.keys() != set(columns):
                        raise ValueError("Inconsistent source columns")
                    values = dict(row)
                    if display:
                        for key, value in row.items():
                            if value is None or value == "":
                                values[key] = "—"
                            elif key in digits:
                                values[key] = format(float(value), f".{digits[key]}f")
                            elif key == "method":
                                values[key] = labels.get(value, value)
                    writer.writerow(values)
        fig.savefig(report / "figure.png", dpi=dpi, metadata={"Author": "DWSH"})
        fig.savefig(report / "figure.pdf", metadata={"Author": "DWSH"})
        report.rename(dest)
