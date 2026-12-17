"""Collect one new coding conversation or one eight-profile tree, without executing submissions.

Use the offline demo to inspect branching first. This optional CLI requires
the openai package, an explicitly configured endpoint and --live.
"""

import argparse
import json
import os
from pathlib import Path

from .coding24 import chat
from .coding32 import prompts, tree


class Client:
    """Adapter for an OpenAI-compatible endpoint that supports function calling."""

    def __init__(self):
        from openai import OpenAI

        self.api = OpenAI(
            base_url=os.environ["OPENAI_API_BASE"],
            api_key=os.environ["OPENAI_API_KEY"],
            timeout=300,
        )
        self.calls = 0

    def __call__(self, role, payload):
        model, messages, tools, limit, temp = payload
        model = prompts.MODEL_NAMES.get(model, model)
        kw = dict(
            model=model,
            messages=messages,
            temperature=temp,
            max_tokens=limit,
            extra_body={"reasoning_effort": "none" if role == "customer" else "medium"},
        )
        if tools:
            kw["tools"] = tools
        response = self.api.chat.completions.create(**kw)
        self.calls += 1
        choice = response.choices[0]
        message = choice.message
        actions = [
            dict(id=t.id, name=t.function.name, arguments=t.function.arguments)
            for t in message.tool_calls or []
        ]
        return dict(
            text=message.content or "",
            actions=actions,
            finish=choice.finish_reason,
            call_id=self.calls,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", choices=["24", "32"])
    parser.add_argument("--task", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument(
        "--model", default="claude-haiku-5-5", help="Full model ID from the selected experiment"
    )
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument(
        "--output", type=Path, required=True, help="New local JSON file for this attempt"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send requests to the configured endpoint. May incur fees.",
    )
    args = parser.parse_args()
    if args.bank == "24":
        if (
            args.task not in chat.TASK_BANK
            or args.arm not in chat.ARMS
            or args.draw not in range(3)
        ):
            parser.error("Unknown 24-function task, rule or trial.")
    else:
        models = {model: tag for tag, model in prompts.MODEL_NAMES.items()}
        if (
            args.task not in prompts.S
            or args.arm not in tree.CORE
            or args.model not in models
            or args.draw not in (0, 1)
        ):
            parser.error("Unknown 32-function task, rule, model or draw.")
    if args.output.exists():
        parser.error("Select a new output file.")
    if not (args.live and os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_API_BASE")):
        parser.error(
            "For a new run supply --live and configure OPENAI_API_BASE and OPENAI_API_KEY. For an offline example run python -m experiments.coding32.demo."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ask = Client()
    if args.bank == "24":
        result = chat.chat(args.task, args.model, args.draw, args.arm, ask)
    else:
        job = dict(
            stage="test",
            model=models[args.model],
            draw=args.draw,
            task=args.task,
            arms=[args.arm],
            style=prompts.STYLES[args.arm],
        )
        result = tree.traverse(job, args.arm, ask)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Collected {ask.calls} responses. Submissions remain unexecuted.")


if __name__ == "__main__":
    main()
