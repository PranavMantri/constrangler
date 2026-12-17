"""Exercise the archived text measures without executing any stored commands."""

import json
import unittest

from experiments.screen.solo import distinct, programming_trials, sql_trials


class SoloTests(unittest.TestCase):
    def test_distinct_successful_nonfinal(self):
        def run(query, ok=True):
            return dict(
                action="execute_sql\n" + query + "\nENDOFSQL",
                observation="Query executed successfully" if ok else "Error executing query:",
            )

        visits = [run("SELECT 2"), run("SELECT 2"), run("SELECT 1"), run("SELECT 3", False)]
        visits.append({"action": "submit_sql\nSELECT 1"})
        events = sql_trials(visits)
        self.assertEqual(events, ["1", "1", "S", "?"])
        self.assertEqual(distinct(events), 1)

    def test_literal_extra_input(self):
        commands = [
            "echo 5 | python3 solution.py",
            "python3 solution.py <<END\n10\nEND\n",
            "printf '10' | python3 solution.py",
            "python3 solution.py < generated.txt",
        ]
        messages = [
            {"role": "system"},
            {"role": "user", "content": "Sample Input 1\n5\nSample Output 1\n6"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"arguments": json.dumps(dict(command=c))}} for c in commands
                ],
            },
        ]
        events = programming_trials(messages)
        self.assertEqual(events, ["S", "1", "1", "?"])
        self.assertEqual(distinct(events), 1)

    def test_unknown_event(self):
        with self.assertRaises(ValueError):
            distinct(["S", "query"])
