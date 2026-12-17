"""Regression checks against reported counts. Never use these constants to build a result."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path

from commshift.common import rows
from reproduce import analyze
from tests.test_release import compare_tables


class PaperResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.out = Path(folder.name)
        with redirect_stdout(io.StringIO()):
            analyze(cls.out)

    def table(self, name):
        with (self.out / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def one(self, filename, **key):
        found = [row for row in self.table(filename) if all(row[k] == v for k, v in key.items())]
        self.assertEqual(len(found), 1, (filename, key))
        return found[0]

    def test_matched_screen(self):
        data = self.table("CommShift")
        self.assertEqual(len(data), 4909)
        self.assertEqual(sum(x["panel"] == "cap10" for x in data), 2654)
        settings = self.table("table1_settings")
        self.assertEqual(len(settings), 22)

        def losses(rows):
            return sum(
                float(r["rule_score"])
                < min(float(r["spelling_score"]), float(r["none_score"])) - 1e-8
                for r in rows
            )

        self.assertEqual(losses([r for r in settings if r["panel"] == "cap10"]), 9)
        self.assertEqual(losses([r for r in settings if r["panel"] == "plain"]), 6)
        strict = self.table("table6_models")
        self.assertEqual((len(strict), losses(strict)), (32, 24))
        self.assertEqual(
            sum(float(r["delta_none"]) > 0 for r in settings if r["panel"] == "cap10"), 1
        )
        self.assertEqual(len(self.table("models_both_rules")), 60)

    def test_banking_and_car(self):
        bank = [r for r in self.table("table6_models") if r["setting"] == "bank"]
        self.assertEqual(len(bank), 7)
        self.assertTrue(all(float(r["rule_action"]) < float(r["none_action"]) for r in bank))
        self.assertEqual(
            sum(float(r["rule_action"]) < float(r["spelling_action"]) for r in bank), 6
        )
        car = self.one("table1_settings", setting="car", panel="cap10")
        self.assertEqual(car["tasks"], "99")
        self.assertAlmostEqual(float(car["delta_none"]), -17.1043771044, places=8)
        for code, count, markers in [("base", 267, 75), ("rw10", 55, 0), ("rwkeep", 168, 41)]:
            row = self.one("car_editors", arm=code)
            self.assertEqual((int(row["passed"]), int(row["sent_counts"])), (count, markers))

    def test_no_responding_user(self):
        for arm, n, all_n, mean in (("base", 89, 174, 2.19), ("plain", 67, 126, 1.13)):
            self.assertEqual(
                int(self.one("solo_checks", study="sql", panel="shared", arm=arm)["alternatives"]),
                n,
            )
            self.assertEqual(
                int(self.one("solo_checks", study="sql", panel="all", arm=arm)["alternatives"]),
                all_n,
            )
            row = self.one("solo_checks", study="mini", panel="paired", arm=arm)
            self.assertEqual(row["tasks"], "36")
            self.assertAlmostEqual(float(row["mean_per_task"]), mean, places=2)

    def test_workflow_success_lengths_and_prices(self):
        direct = self.one("table3_workflow", solver="haiku", condition="w02")
        silent = self.one("table3_workflow", solver="haiku", condition="w03")
        self.assertEqual((direct["failures"], silent["failures"]), ("62", "10"))
        self.assertEqual((direct["joint"], silent["joint"]), ("11", "134"))
        self.assertEqual((silent["lost_prices"], silent["refills"]), ("9", "96"))
        self.assertAlmostEqual(float(silent["words"]) - float(direct["words"]), 0.534375)
        pairs = self.one("workflow_pairs", solver="haiku", reference="w02", comparison="w03")
        self.assertEqual(
            [pairs[k] for k in ("both", "gains", "losses", "neither")], ["254", "56", "4", "6"]
        )
        self.assertEqual(
            self.one("table3_workflow", solver="lite", condition="w03")["joint"], "165"
        )
        waves = [r for r in self.table("table7_repeats") if r["solver"] == "haiku"]
        self.assertEqual(len(waves), 4)
        self.assertTrue(all(int(r["w03"]) > int(r["w02"]) for r in waves))

    def test_editor_notice_and_two_manuals(self):
        matrix = {r["condition"]: r for r in self.table("table8_notices")}
        self.assertEqual(len(matrix), 16)
        codes = ["s01", "s02", "s03", "s04", "s11", "s12", "s15", "s16"]
        self.assertEqual(
            [int(matrix[k]["pooled"]) for k in codes], [592, 233, 590, 359, 330, 643, 763, 845]
        )
        for r in matrix.values():
            self.assertEqual(int(r["sonnet"]) + int(r["glm"]), int(r["pooled"]))
            self.assertEqual(r["trials"], "1232")
        self.assertEqual(int(matrix["s04"]["handoffs"]) - int(matrix["s03"]["handoffs"]), 208)
        for cond in ("s11", "s12"):
            self.assertEqual(matrix[cond]["draft"], matrix[cond]["sent"])
        for cond, n, after in [("s03", 506, 958), ("s04", 274, 933)]:
            row = self.one("remaining_steps", condition=cond)
            self.assertEqual(
                [int(row[k]) for k in ("picture_passes", "picture_after_customer_steps")],
                [n, after],
            )

    def test_notice_handoffs(self):
        # Unique conversations with a handoff, counted from tool-call events.
        observed = {r["condition"]: int(r["handoffs"]) for r in self.table("table8_notices")}
        counts = [674, 1027, 667, 875, 861, 648, 725, 1006, 687, 763, 903, 622, 938, 526, 485, 406]
        self.assertEqual(observed, {f"s{i:02}": n for i, n in enumerate(counts, 1)})

    def test_error_replays(self):
        for manual, before, after in [("stock", 57, 107), ("owner", 0, 1), ("generic", 43, 117)]:
            for arm, n in [("base", before), ("cap10", after)]:
                row = self.one("tool_ownership", manual=manual, part="post", arm=arm)
                self.assertEqual((row["n"], int(row["handoff"])), ("1120", n))
        for arm, n in [("base", 432), ("cap10", 380)]:
            row = self.one("tool_ownership", manual="stock", part="pre", arm=arm)
            self.assertEqual((row["n"], int(row["invalid"])), ("560", n))

    def test_lookup_probabilities_and_actual_calls(self):
        for label, a, b in [
            ("spelling", 77.73, 18.18),
            ("final_swap", 22.27, 9.54),
            ("ten_words", 1.87, 1.03),
        ]:
            r = self.one("figure3_lookup", path=label)
            self.assertAlmostEqual(float(r["case33"]), a, places=2)
            self.assertAlmostEqual(float(r["mean"]), b, places=2)
        self.assertEqual(self.one("figure3_cases", case="33")["task"], "T130")
        self.assertEqual(self.one("figure3_lookup", path="final_swap")["to_wait"], "11")
        self.assertEqual(self.one("figure3_lookup", path="spelling")["favored_call"], "23")
        for cond, counts in [("s11", (50, 1191, 1218)), ("s12", (361, 1222, 1229))]:
            r = self.one("lookup_timing", condition=cond)
            self.assertEqual(
                tuple(int(r[k]) for k in ("all_three_first", "by_second", "by_end")), counts
            )

    def test_controlled_diagnosis(self):
        for arm, n in [("base", 53), ("cap10", 33)]:
            self.assertEqual(int(self.one("figure1_requests", arm=arm)["speed"]), n)
        for start, counts in [("free", [14, 47]), ("speed", [43, 48]), ("wifi", [5, 48])]:
            actual = [
                int(self.one("table4_exchanges", start=start, world=fault, arm="cap10")["repairs"])
                for fault in ["network", "wifi"]
            ]
            self.assertEqual(actual, counts)
        for arm, repairs in [("base", "27"), ("placebo", "24"), ("cap10", "10")]:
            r = self.one("figure4_switches", source="hidden", arm=arm, world="network")
            self.assertEqual(r["repairs"], repairs)
            self.assertEqual(
                self.one("figure4_switches", source="hidden", arm=arm, world="wifi")["repairs"],
                "32",
            )
        row = self.one("manual", cue="both", arm="cap10", points_to="perm")
        self.assertEqual(row["permissions"], "53")

    def test_instruction_and_planning(self):
        comparisons = self.table("table2_instructions")
        self.assertEqual([int(x["passes"]) for x in comparisons], [222, 236, 223, 203, 199, 181])
        self.assertEqual(self.one("planning", arm="always_plain")["passes"], "206")
        self.assertEqual(self.one("planning", arm="only_after_plain")["passes"], "224")

    def test_programs_and_audit(self):
        self.assertEqual(len(self.table("grading_corrections")), 12)
        self.assertEqual(len(self.table("coding_trees")), 768)
        self.assertEqual(len(self.table("table9_functions")), 32)
        self.assertEqual(len(rows("coding/branches.csv")), 4861)
        for arm, expected in [("base", (775, 818, 901)), ("cap10", (601, 613, 711))]:
            row = self.one("table5_programs", arm=arm)
            self.assertEqual(
                tuple(int(row[k]) for k in ("original", "audited", "maximum")), expected
            )
        self.assertTrue(
            all(
                int(row["audited"]) <= int(row["maximum"]) <= 8
                for row in self.table("coding_trees")
            )
        )

    @unittest.skipUnless(find_spec("numpy"), "Install optional dependencies for bootstrap checks")
    def test_intervals_and_multiple_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                analyze(Path(tmp), intervals=True)
            compare_tables(self, Path(tmp))

            def read(name):
                with (Path(tmp) / name).open(encoding="utf-8") as stream:
                    return list(csv.DictReader(stream))

            table = {r["contrast"]: r for r in read("contrasts.csv")}
            for label, limits in [
                ("car / cap10 minus none", (-22.18855, -12.22222)),
                ("haiku: silent minus direct / passed", (10.9375, 21.875)),
                ("Gemma: told10 minus silent10", (-22.24026, -15.17857)),
                ("32 functions: strict minus spelling / maximum", (-28.515625, -11.621094)),
            ]:
                for k, want in zip(("lower", "upper"), limits):
                    self.assertAlmostEqual(float(table[label][k]), want, places=5)
            self.assertEqual(
                table["car / cap10 minus none (Appendix A sensitivity)"]["draws"], "10000"
            )
            holm = [float(x["p_holm"]) for x in read("workflow_inference.csv") if x["p_holm"]]
            self.assertEqual(len(holm), 6)
            self.assertAlmostEqual(min(holm), 0.1267787)

    @unittest.skipUnless(
        find_spec("matplotlib") and find_spec("reportlab"),
        "Install optional dependencies for plots",
    )
    def test_vector_figures(self):
        from commshift.figures import draw

        draw(self.out)
        files = list((self.out / "figures").glob("*.pdf"))
        self.assertEqual({p.stem for p in files}, {"overview", "told", "lookup", "switch", "users"})
        self.assertTrue(all(p.read_bytes().startswith(b"%PDF-") for p in files))
