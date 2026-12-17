"""Check separation of user and solver information, branching and audited grading."""

import io
import json
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from commshift import coding
from experiments.coding24 import chat, grade
from experiments.coding32 import prompts, specs, tree
from experiments.coding32.demo import example


def reply(text="", tool="", **kw):
    actions = [] if not tool else [dict(id="tool", name=tool, arguments=json.dumps(kw))]
    return dict(call_id=1, finish="stop", text=text, actions=actions)


class Planning(unittest.TestCase):
    def test_user_variants(self):
        self.assertEqual(len(chat.TASK_BANK), 24)
        for task in chat.TASK_BANK.values():
            for trial in range(3):
                flags = chat.flags_for(task, trial)
                self.assertEqual(list(flags.values()).count("alt"), 2)
                self.assertEqual(len(task["inputs"]), 16)
                self.assertEqual(len(flags), 3)

    def test_switch_after_private_plan(self):
        task = "format_duration"
        calls = []

        def scripted(role, payload):
            calls.append((role, payload))
            if len(calls) == 1:
                return reply("never delivered", "plan_questions", questions=["How should I round?"])
            if len(calls) == 2:
                return reply("How should I round?")
            if role == "customer":
                return reply('{"reply":"Round down."}')
            return reply(
                "ignore this too", "submit_code", code="def format_duration(seconds): pass"
            )

        r = chat.chat(task, "m", 0, "only_after_plain", scripted)
        self.assertEqual((r["words"], r["questions"]), (4, 1))
        self.assertEqual([k for k, _ in calls], ["actor", "actor", "customer", "actor"])
        before = calls[0][1][1]
        after = calls[1][1][1]
        rules = chat.POLICY["rules"]
        self.assertIn(rules["placebo"]["sys"], before[0]["content"])
        self.assertIn(rules["plain"]["sys"], after[0]["content"])
        self.assertNotIn("never delivered", str(calls[2]))
        self.assertNotIn("plan_questions", str(calls[2]))
        self.assertNotIn("system-reminder", str(calls[2]))
        self.assertIn("Round down.", str(calls[3]))

    def test_parse_and_early_stop(self):
        self.assertEqual(chat.user_reply('junk {"reply":"first"} {"reply":"second"}'), "second")
        self.assertEqual(chat.user_reply("ordinary text"), "ordinary text")
        r = chat.chat(
            "format_duration",
            "m",
            0,
            "none",
            lambda *_: reply(tool="submit_code", code="def wrong(): pass"),
        )
        self.assertEqual(r["code"], "")

    def test_grader_requires_explicit_isolation(self):
        with patch.object(grade, "_run", side_effect=AssertionError("Unexpected execution")):
            with self.assertRaises(RuntimeError):
                grade.grade("pass", chat.TASK_BANK["format_duration"], {})


class Branches(unittest.TestCase):
    def test_question_bound(self):
        once, all_three = example((0,)), example((0, 1, 2))
        self.assertEqual([len(r["worlds"]) for r in once], [4, 4])
        self.assertEqual([len(r["worlds"]) for r in all_three], [1] * 8)
        self.assertEqual(coding.compatible("011", ["100", "001"]), {"001", "011"})

    def test_no_hidden_solution_in_reader_payload(self):
        for task in specs.S:
            payload = prompts.reader(task, ["Past"], "Please clarify.")
            fields = json.loads(payload[1][-1]["content"])
            self.assertEqual(
                set(fields),
                {
                    "task",
                    "topics_in_order",
                    "earlier_assistant_messages",
                    "latest_assistant_message",
                },
            )
            self.assertEqual(len(fields["topics_in_order"]), 3)
            self.assertEqual(prompts.decode(task, reply("100")), ((prompts.order(task)[0],), True))
            self.assertEqual(prompts.decode(task, reply("N/A")), ((), False))
            self.assertEqual(prompts.statement(task, "111", ()), prompts.NONE)

    def test_partitions(self):
        leaf = dict(task="t", program="", profiles=" ".join(coding.PROFILES), answers="000")
        counts = coding.count_tree([leaf], {})
        self.assertEqual(counts["maximum"], 1)
        self.assertEqual(counts["audited"], 0)
        with self.assertRaisesRegex(ValueError, "twice"):
            coding.count_tree([leaf, leaf], {})
        with self.assertRaisesRegex(ValueError, "Invalid answer partition"):
            coding.count_tree([dict(leaf, answers="100")], {})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            coding.count_tree([dict(leaf, answers="111", profiles="111")], {})

    def test_all_targets_conflict(self):
        targets, corrected = coding.audited_targets()
        self.assertEqual(coding.verify_targets(targets), 896)
        self.assertEqual({r["task"] for r in corrected}, {"qualifiers"})
        # A single pair with equal answers invalidates the argument for that function.
        t = targets["session_sizes"]
        with self.assertRaisesRegex(ValueError, "Indistinguishable"):
            coding.verify_targets({"session_sizes": {**t, "000": t["001"]}})

    def test_attempted_program_is_data(self):
        record = dict(returned="11111111", outputs=[False] * 8)
        self.assertFalse(coding.equivalent(False, 0))
        self.assertTrue(coding.equivalent([{"x": 1.0}], [{"x": 1.00000001}]))
        self.assertEqual(coding.audited_match(record, {"000": [False] * 8}), "000")
        self.assertEqual(
            coding.audited_match(dict(record, returned="11111110"), {"000": [False] * 8}), ""
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            coding.audited_match(record, {"000": [False] * 8, "001": [False] * 8})

    def test_schedule_does_not_double_count_arms(self):
        schedule = tree.verify_schedule()
        self.assertEqual(schedule["main0"], 640)
        self.assertEqual(schedule["main1"], 384)
        self.assertEqual(tree.CORE, ("cap10", "placebo", "base", "bare", "literal", "plain"))


class NoAccidentalBilling(unittest.TestCase):
    def test_coding_cli_takes_explicit_opt_in(self):
        from experiments.coding_run import main

        args = [
            "coding_run",
            "24",
            "--task",
            "format_duration",
            "--arm",
            "none",
            "--output",
            "draft.json",
        ]
        with (
            patch("sys.argv", args),
            patch("experiments.coding_run.Client") as client,
            redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                main()
            client.assert_not_called()

    def test_telecom_live_needs_task_selection(self):
        from experiments.telecom.run import main

        with (
            patch("sys.argv", ["run", "--live", "--output", "private"]),
            patch("experiments.telecom.run.run") as collect,
            redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                main()
            collect.assert_not_called()
