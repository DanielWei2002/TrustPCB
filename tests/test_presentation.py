"""Synthetic presentation checks. Author: DWSH."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from trustpcb.common.presentation import STYLES, export_report, figure, plot_series, reliability_axes


class PresentationTest(unittest.TestCase):
    def test_report(self):
        fig, ax = figure("Coverage", "Risk")
        style = STYLES["weighted_trustpcb_risk"]
        plot_series(ax, [0, 1], [None, 0.12567], style, kind="risk_coverage",
                    bounds=([None, .10], [None, .16]), interval_label="95% CI")
        self.assertEqual(ax.lines[0].get_drawstyle(), "steps-pre")
        self.assertEqual(len(ax.collections), 1)
        ax.legend()
        rows = [dict(method="weighted_trustpcb_risk", aurc=.12567)]
        with TemporaryDirectory(dir=".") as temp:
            dest = Path(temp).relative_to(Path.cwd()) if Path(temp).is_absolute() else Path(temp)
            report = dest / "sample"
            export_report(report, fig, rows)
            for name, value in [("source", ".12567"), ("table", ".1257")]:
                with (report / (name + ".csv")).open(encoding="utf-8") as f:
                    row = next(csv.DictReader(f))
                self.assertEqual(row["aurc"], "0" + value)
                self.assertEqual(row["method"], style.label if name == "table" else rows[0]["method"])
            self.assertTrue((report / "figure.pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue((report / "figure.png").read_bytes().startswith(b"\x89PNG"))
            with self.assertRaises(FileExistsError):
                export_report(report, fig, rows)

    def test_invalid_interval(self):
        _, ax = figure("Confidence", "Correctness")
        reliability_axes(ax)
        self.assertEqual(ax.get_xlim(), (0, 1))
        with self.assertRaises(ValueError):
            plot_series(ax, [.2], [.3], STYLES["raw_confidence_risk"],
                        bounds=([.4], [.1]), interval_label="95% CI")
