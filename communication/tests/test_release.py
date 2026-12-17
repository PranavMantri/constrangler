"""Checks for the portable data release and its human-readable documentation."""

import csv
import io
import json
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from commshift.activation import explain, verify_paths
from commshift.common import ROOT, rows


class ReleaseFiles(unittest.TestCase):
    def test_relative_links(self):
        for folder in (ROOT, ROOT / "data", ROOT / "docs"):
            for source in folder.glob("*.md"):
                for href in re.findall(r"\]\(([^)]+)\)", source.read_text(encoding="utf-8")):
                    if href.startswith(("https://", "http://")):
                        continue
                    name, _, anchor = href.partition("#")
                    dest = (source.parent / name).resolve() if name else source
                    with self.subTest(source=source.name, href=href):
                        self.assertTrue(dest.is_relative_to(ROOT) and dest.exists())
                        if anchor:
                            headings = [
                                re.sub(r"[^\w -]", "", h.lstrip("# ").lower()).replace(" ", "-")
                                for h in dest.read_text(encoding="utf-8").splitlines()
                                if h.startswith("#")
                            ]
                            self.assertIn(anchor, headings)

    def test_all_inputs_are_covered(self):
        manifest = (ROOT / "data/SHA256SUMS").read_text(encoding="ascii")
        actual = {line.split("  ", 1)[1] for line in manifest.splitlines()}
        paths = (
            list((ROOT / "data").glob("*/*.csv"))
            + list((ROOT / "data").glob("*/*.jsonl"))
            + list((ROOT / "experiments").glob("*/*.json"))
        )
        self.assertEqual(actual, {str(p.relative_to(ROOT).as_posix()) for p in paths})

    def test_program_outputs_are_measurements(self):
        with (ROOT / "data/coding/outputs.jsonl").open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                self.assertEqual(
                    set(record), {"program", "task", "original", "outputs", "returned"}
                )
                self.assertRegex(record["program"], r"^[0-9a-f]{16}$")
                self.assertRegex(record["returned"], r"^[01]{8}$")
                self.assertRegex(record["original"], r"^(?:[01]{3})?$")
                self.assertEqual(len(record["outputs"]), 8)

    def test_case_readout(self):
        output = io.StringIO()
        with redirect_stdout(output):
            explain(33)
        for result in ["77.73%", "22.27%", "1.87%", "T130"]:
            self.assertIn(result, output.getvalue())
        with self.assertRaisesRegex(ValueError, "Unknown case"):
            explain(155)

    def test_detect_control_failure_in_a_second_readout(self):
        grid = [r for r in rows("telecom/activation.csv") if r["case"] == "33"]
        verify_paths(grid)
        # The wait score is independent of the saved opening probability check.
        next(r for r in grid if r["path"] == "every_15")["wait_logit"] = "-1"
        with self.assertRaisesRegex(ValueError, "Replay control"):
            verify_paths(grid)

    def test_replay_order_and_task_codes(self):
        cases = rows("telecom/cases.csv")
        tasks = {r["task"] for r in rows("telecom/notices.csv")}
        self.assertEqual({r["task"] for r in cases}, tasks)
        self.assertEqual(sorted(int(r["replay_order"]) for r in cases), list(range(1, 155)))
        self.assertEqual(next(r["task"] for r in cases if r["case"] == "33"), "T130")


def compare_tables(test, output: Path):
    """Allow floating roundoff across architectures. All identifiers must match."""
    tables = list((ROOT / "docs/tables").glob("*.csv"))
    test.assertEqual(len([p for p in tables if p.name.startswith("table")]), 9)
    for preview in tables:
        with (
            preview.open(encoding="utf-8", newline="") as left,
            (output / preview.name).open(encoding="utf-8", newline="") as right,
        ):
            for line, (a, b) in enumerate(zip(csv.reader(left), csv.reader(right), strict=True), 1):
                for col, (x, y) in enumerate(zip(a, b, strict=True), 1):
                    if x != y:
                        with test.subTest(table=preview.name, line=line, col=col):
                            if "." in x and "." in y:
                                test.assertAlmostEqual(float(x), float(y), places=7)
                            else:
                                test.assertEqual(x, y)
