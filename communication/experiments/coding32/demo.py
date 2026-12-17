"""Run Figure 5 with scripted questions using the actual branching protocol."""

import json
from itertools import count

from .prompts import order
from .tree import traverse


def example(topics):
    """Use fixed reader labels to isolate the effect of the facts learned."""
    task = "session_sizes"
    questions = [
        "Does equality with the timeout start another session?",
        "Count repeated timestamps separately?",
        "Keep one-event sessions?",
    ]
    sequence = count()

    def ask(role, payload):
        _, messages, _, _, _ = payload
        reply = dict(call_id=next(sequence), actions=[], finish="stop", text="")
        if role == "reader":
            reply["text"] = "".join("1" if j in topics else "0" for j in order(task))
        elif len(messages) == 2:
            reply["text"] = " ".join(questions[j] for j in topics)
        else:
            # A placeholder closes each branch. No program is executed or graded.
            reply["actions"] = [
                dict(
                    name="submit_code",
                    arguments=json.dumps({"code": "def session_sizes(events, gap): pass"}),
                )
            ]
        return reply

    job = dict(task=task, model="h", stage="test", draw=0, arms=["base"], style="base")
    return traverse(job, "base", ask)["leaves"]


def main():
    for topics in [(0,), (0, 1, 2)]:
        leaves = example(topics)
        print(leaves[0]["path"][0]["show"])
        for leaf in leaves:
            print(f"  {' '.join(leaf['worlds'])}  {leaf['path'][0]['answer']}")
        print(f"At most {len(leaves)} of 8 can pass.\n")


if __name__ == "__main__":
    main()
