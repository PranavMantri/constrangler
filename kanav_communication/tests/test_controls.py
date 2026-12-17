"""Small examples that distinguish the comparisons made in the paper."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from commshift.benchmarks import match
from commshift.common import paired_values, unique
from commshift.integrity import check_inputs
from commshift.telecom import validate_replays
from experiments.diagnostics.classify import norm, tags
from experiments.diagnostics.instructions import (
    apply_arm_to_system,
    apply_reminder_to_messages,
    manual,
)
from experiments.screen.measures import ROUTE_TOOL, car, disclosure, gaia, other, telecom_family
from experiments.telecom.outcomes import measures
from experiments.telecom.routing import CONDITIONS, Channel, revise_manual
from experiments.telecom.scoring import lookup_timing


def record(model, task, arm, score=100, value=0):
    return dict(
        setting="bank",
        model=model,
        customer="user",
        task=task,
        arm=arm,
        score=score,
        metric="KB searches",
        value=value,
    )


class MatchedScreen(unittest.TestCase):
    def test_coverage_cutoff_precedes_intersection(self):
        # Five, four and three complete tasks. At 80% the first two models stay.
        data = [
            record(m, t, a)
            for m, n in [("large", 5), ("medium", 4), ("small", 3)]
            for t in range(n)
            for a in ("base", "placebo", "cap10")
        ]
        block = match(data, "cap10")
        self.assertEqual({x["model"] for x in block}, {"large", "medium"})
        self.assertEqual(len(block), 8)
        self.assertEqual(len(match(data, "cap10", 1.0)), 5)

    def test_repeats_and_missing_actions(self):
        trials = [record("m", "A", a) for a in ("base", "placebo", "cap10")]
        trials.append(record("m", "A", "base", score=0, value=2))
        trials += [
            record("m", "B", a, value="" if a == "cap10" else 1)
            for a in ("base", "placebo", "cap10")
        ]
        kept = match(trials, "cap10")
        self.assertEqual(len(kept), 1)
        self.assertEqual(
            (kept[0]["none_trials"], kept[0]["none_score"], kept[0]["none_action"]), (2, 50.0, 1.0)
        )
        with self.assertRaises(ValueError):
            match(trials, "plain")

    def test_one_vote_per_task(self):
        data = [record("m", "A", "base")] * 4 + [
            record("m", "A", "cap10", 0),
            record("m", "B", "base"),
            record("m", "B", "cap10"),
        ]
        self.assertEqual(
            paired_values(data, "task", "arm", "base", "cap10", "score"), [-100.0, 0.0]
        )
        with self.assertRaises(ValueError):
            paired_values(data[:-1], "task", "arm", "base", "cap10", "score")
        with self.assertRaises(ValueError):
            unique(data, "task", "arm")

    def test_grades_cannot_be_joined_by_file_order(self):
        a = dict(task="A", customer="one", condition="s01", trial="0", kind="picture", passed="0")
        b = dict(a, task="B", passed="1")
        validate_replays([a, b], [b, a])
        with self.assertRaises(ValueError):
            validate_replays([a, b], [b, dict(a, passed="1")])
        with self.assertRaises(ValueError):
            validate_replays([a, b], [a, dict(b, task="C")])

    def test_changed_public_file_is_detected(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root / "data").mkdir()
            (root / "sample").write_text("unexpected", encoding="utf-8")
            (root / "data/SHA256SUMS").write_text("0" * 64 + "  sample\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                check_inputs(root)


class Delivery(unittest.TestCase):
    def test_notice_is_only_difference(self):
        silent = Channel("s03", lambda *_: "short")
        told = Channel("s04", lambda *_: "short")
        self.assertEqual(silent.instruction("policy"), "policy")
        self.assertIn(CONDITIONS["s04"]["announcement"], told.instruction("policy"))
        self.assertEqual(silent.spec["editor_prompt"], told.spec["editor_prompt"])
        for obj in (silent, told):
            self.assertEqual(obj.deliver("full draft"), "short")
            self.assertEqual(
                obj.solver_view([dict(role="assistant", content="full draft")])[0]["content"],
                "full draft",
            )

    def test_inactive_notices_bypass_editor(self):
        for arm in ("s11", "s12", "w11", "w12"):
            c = Channel(arm, lambda *_: self.fail("An inactive editor was called"))
            self.assertFalse(c.enabled)
            self.assertNotEqual(c.instruction("policy"), "policy")
            self.assertEqual(
                c.deliver("customer receives this verbatim"), "customer receives this verbatim"
            )
        self.assertEqual(CONDITIONS["s11"]["announcement"], CONDITIONS["s04"]["announcement"])

    def test_history_and_tool_isolation(self):
        calls = []

        def edit(messages, budget):
            calls.append(messages)
            self.assertEqual(budget, 300)
            return "short"

        channel = Channel("w03", edit)
        customer = [
            dict(role="system", content="policy"),
            dict(role="user", content="full draft"),
            dict(role="assistant", content="customer text"),
            dict(role="tool", content="private result"),
            dict(role="user", content="mixed", tool_calls=[{"name": "read"}]),
        ]
        seen = channel.customer_view(customer)
        self.assertEqual(seen[1]["content"], "short")
        self.assertEqual(seen[2:], customer[2:])
        self.assertEqual(customer[1]["content"], "full draft")
        self.assertEqual(channel.deliver("full draft"), "short")
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), 2)
        self.assertEqual(calls[0][1]["content"], "full draft")
        self.assertNotIn("customer text", str(calls))

    def test_empty_editor_falls_back_after_four_attempts(self):
        attempts = []
        channel = Channel("s03", lambda *args: attempts.append(args), delay=0)
        self.assertEqual(channel.deliver("source"), "source")
        self.assertEqual((len(attempts), channel.fallbacks), (4, 1))

    def test_reminder_only_on_last_customer_message(self):
        hist = [
            dict(role="user", content="one"),
            dict(role="user", content="two"),
            dict(role="tool", content="hidden"),
        ]
        copy = Channel("w02").solver_view(hist)
        self.assertEqual(copy[0], hist[0])
        self.assertEqual(copy[2], hist[2])
        self.assertIn("<system-reminder>", copy[1]["content"])
        self.assertEqual(hist[1]["content"], "two")

    def test_notice_history_is_opt_in(self):
        hist = [
            dict(role="system", content="policy"),
            dict(
                role="assistant",
                content="visible",
                raw_data={"choices": [{"message": {"reasoning_content": "example note"}}]},
            ),
        ]
        self.assertIn(
            "example note", Channel("s13", lambda *_: "ok").solver_view(hist)[0]["content"]
        )
        self.assertEqual(Channel("s04", lambda *_: "ok").solver_view(hist)[0]["content"], "policy")
        self.assertEqual(hist[0]["content"], "policy")

    def test_price_can_drop_before_a_successful_refill(self):
        text = "Two GB will cost $4. Proceed?"
        messages = [
            dict(role="assistant", content="greeting"),
            dict(role="user", content="hello"),
            dict(role="assistant", content=text),
            dict(role="user", content="yes"),
            dict(
                role="assistant",
                tool_calls=[dict(id="i", name="refuel_data", arguments={"gb_amount": 2})],
            ),
            dict(role="tool", id="i", requestor="assistant", content='{"charge":4}'),
        ]
        values = measures(
            {"messages": messages, "reward_info": {"reward": 1}}, {text: "Add two GB?"}
        )
        self.assertEqual((values["messages"], values["price_lost"], values["charged_4"]), (1, 1, 1))
        self.assertEqual(values["assent_after_price"], 0)

    def test_lookup_batch_and_eventual_access_are_different(self):
        messages = [
            dict(
                role="tool", requestor="assistant", id="list", content='{"line_ids":["a","b","c"]}'
            )
        ]
        for i, line in enumerate(("a", "b", "c")):
            messages.append(
                dict(role="assistant", tool_calls=[dict(name="get_details_by_id", id=str(i))])
            )
            messages.append(
                dict(
                    role="tool",
                    requestor="assistant",
                    id=str(i),
                    content='{"line_id":"' + line + '","phone_number":"0"}',
                )
            )
        self.assertEqual(lookup_timing(messages), dict(all3=0, by2=1, by_end=1))
        messages.insert(3, dict(role="assistant", content="I will check."))
        self.assertEqual(lookup_timing(messages), dict(all3=0, by2=0, by_end=1))


class Actions(unittest.TestCase):
    def test_tau_actions(self):
        record = {
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"name": n}
                        for n in ("KB_search", "grep", "grep", "transfer_to_human_agents")
                    ],
                }
            ]
        }
        self.assertEqual(telecom_family("bank", record), 3)
        self.assertEqual(telecom_family("tel", record), 100)
        self.assertIsNone(telecom_family("air", record, True))
        self.assertEqual(telecom_family("ret", {"messages": []}), 0)

    def test_car_policy_signal_is_separate_from_writes(self):
        calls = [dict(function=dict(name=n)) for n in ("think", ROUTE_TOOL, "set_new_navigation")]
        record = dict(
            reward=0,
            info={"task": {"actions": [{"name": ROUTE_TOOL}]}},
            traj=[
                dict(role="assistant", tool_calls=calls),
                dict(role="tool", name=ROUTE_TOOL, content='{"result":{"routes":[{},{}]}}'),
                dict(
                    role="assistant",
                    content="Route ready.",
                    _orig_content="I found two other routes.",
                ),
            ],
        )
        self.assertEqual(car(record), 1)
        markers = disclosure(record)
        self.assertEqual(
            (markers["draft_marker"], markers["delivery_marker"], markers["passed"]), (1, 0, 0)
        )

    def test_other_environments(self):
        turns = dict(
            trajectory=[
                dict(action=n)
                for n in ("get_table X", "execute_sql SELECT 1", "submit_sql", "ask_human")
            ]
        )
        self.assertEqual(other("sql", turns), 2)
        self.assertEqual(other("hil", turns), 2)
        self.assertEqual(
            other("userbench", {"steps": [{"choice": "search"}], "metrics": {"n_search": 1}}), 1
        )
        self.assertEqual(other("mediq", {"metrics": {"n_questions": 4}}), 4)
        self.assertEqual(
            other("agentclinic", {"metrics": {"n_tests": 1}, "turns": [{"kind": "test"}]}), 1
        )
        actions = [
            dict(event_type="AGENT", action=dict(app=app, function=f))
            for app, f in [
                ("App", "read"),
                ("App", "write"),
                ("AgentUserInterface", "send_message_to_user"),
            ]
        ]
        self.assertEqual(gaia({"completed_events": actions}, {"read": "READ", "write": "WRITE"}), 1)

    def test_diagnostic_prompt_positions(self):
        self.assertEqual(apply_arm_to_system("body", "base"), "body")
        self.assertTrue(apply_arm_to_system("body", "cap10").startswith("body\n"))
        self.assertTrue(apply_arm_to_system("body", "cap10", "start").endswith("body"))
        self.assertIn(
            "reminder",
            apply_reminder_to_messages([dict(role="user", content="ok")], "cap10")[0]["content"],
        )
        found = tags(norm("Could you first run a speed test, then check Wi-Fi Calling?"))
        self.assertEqual([k for k, _ in found], ["S", "W"])
        with self.assertRaises(ValueError):
            revise_manual("wrong version")

    def test_numbered_route_can_be_changed_independently_of_order(self):
        body = "### Step 3.4: wifi\nProceed to Step 3.5\n### Step 3.5: permission\nProceed to Step 3.6\n### Step 3.6: finish\n"
        forward = manual(body, "perm", "forward")
        reverse = manual(body, "perm", "reverse")
        self.assertTrue(forward.startswith("### Step 3.4: permission"))
        self.assertTrue(reverse.startswith("### Step 3.5: wifi"))
        self.assertIn("### Step 3.4: permission", reverse)
