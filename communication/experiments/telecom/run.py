"""Run a telecom condition. Defaults to scripted, offline model calls.

Requires the tau2 environment described in docs/experiments.md. A fresh
simulation with a paid provider requires --live and explicit task choices.
"""

import csv
import json
import os
import sys
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from .routing import CONDITIONS, END_TOKEN, TASKS, Channel, revise_manual
from .scoring import score

SOLVERS = {
    "haiku": "claude-haiku-5-5",
    "lite": "gemini-3.5-flash-lite",
    "gemma": "gemma-4-26b-a4b-it",
}
CUSTOMERS = {"sonnet": "claude-sonnet-5-5", "glm": "glm-5.2", "gemma": SOLVERS["gemma"]}


def fixture(**kw):
    """Exercise a real phone tool and two deliveries with scripted responses."""
    from litellm import ModelResponse
    from litellm.types.utils import Usage

    role = kw["extra_headers"]["x-study-role"]
    messages = kw["messages"]
    n = sum(m["role"] == "assistant" for m in messages)
    answer = {"role": "assistant"}
    if role == "editor":
        answer["content"] = "Edited reply " + str(len(messages[-1]["content"]))
    elif role == "solver":
        answer.update(
            content=f"Original draft {n}. Please tell me what happened on your phone today.",
            reasoning_content=f"Example note {n}",
        )
    elif role == "customer":
        if n == 0:
            answer["content"] = "My phone does not work."
        elif n == 1:
            answer.update(
                content=None,
                tool_calls=[
                    dict(
                        id="test_call",
                        type="function",
                        function=dict(name="check_status_bar", arguments="{}"),
                    )
                ],
            )
        elif n == 2:
            answer["content"] = "The status bar is blank."
        else:
            answer["content"] = "###STOP###"
    else:
        raise ValueError("Unexpected role")
    resp = ModelResponse(
        model="gpt-4o-mini",
        choices=[
            dict(
                index=0,
                message=answer,
                finish_reason="tool_calls" if "tool_calls" in answer else "stop",
            )
        ],
    )
    resp.usage = Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30)
    return resp


def options(role, model, endpoint):
    solving = role == "solver"
    kwargs = {
        "api_base": endpoint,
        "temperature": 0.6 if solving else 0.0,
        "timeout": 300 if role == "editor" else 900,
        "extra_headers": {"x-study-role": role},
    }
    if model.startswith(("claude", "gemini")):
        if solving:
            kwargs["extra_body"] = {"reasoning_effort": "medium"}
            if model.startswith("claude"):
                kwargs["max_tokens"] = 8000
    else:
        think = solving or (role == "customer" and model.startswith("gemma"))
        flags = {"thinking": think}
        if not solving:
            flags["enable_thinking"] = think
        kwargs["extra_body"] = {"chat_template_kwargs": flags}
        if think and not solving:
            kwargs["max_tokens"] = 4096
    return kwargs


def configure(stack, channel):
    """Install the two independent history views only for this run."""
    import tau2.agent.llm_agent as agent
    import tau2.domains.telecom.environment as env
    import tau2.user.user_simulator as customer

    stack.enter_context(
        patch.object(agent, "AGENT_INSTRUCTION", channel.instruction(agent.AGENT_INSTRUCTION))
    )
    original_solver, original_user = agent.generate, customer.generate

    def solve(*a, **kw):
        kw["messages"] = channel.solver_view(kw["messages"])
        reply = original_solver(*a, **kw)
        if isinstance(reply.content, str) and (hit := END_TOKEN.search(reply.content)):
            reply.content = reply.content[: hit.start()].rstrip() or None
        return reply

    def simulate(*a, **kw):
        kw["messages"] = channel.customer_view(kw["messages"])
        for i in range(4):
            if i:
                kw["temperature"] = 0.7
            reply = original_user(*a, **kw)
            text = reply.content or ""
            if (
                (text.strip() or reply.tool_calls)
                and "<channel|>" not in text
                and "<|channel" not in text
            ):
                break
        return reply

    stack.enter_context(patch.object(agent, "generate", solve))
    stack.enter_context(patch.object(customer, "generate", simulate))
    kind = channel.spec["manual"]
    if kind == "stock":
        return
    original_init = env.TelecomEnvironment.__init__
    folder = Path(env.TELECOM_MAIN_POLICY_PATH).parent
    manual = (folder / "tech_support_manual.md").read_text(encoding="utf-8")
    workflow = (folder / "tech_support_workflow.md").read_text(encoding="utf-8")

    def init(self, domain_name, policy, tools, user_tools):
        if kind == "fixed":
            policy = revise_manual(policy)
        elif kind == "workflow":
            if manual in policy:
                policy = policy.replace(manual, workflow, 1)
            if workflow not in policy:
                raise ValueError("Missing workflow policy")
        else:
            raise ValueError(kind)
        original_init(self, domain_name, policy, tools, user_tools)

    stack.enter_context(patch.object(env.TelecomEnvironment, "__init__", init))


def run(args):
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    import tau2.utils.llm_utils as llm
    from tau2 import cli

    spec = CONDITIONS[args.condition]
    endpoint = os.environ["OPENAI_API_BASE"] if args.live else "http://127.0.0.1:1/v1"
    solver = SOLVERS[args.solver]
    user = CUSTOMERS[args.customer]
    path = args.output.resolve()
    path.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        if not args.live:
            stack.enter_context(patch.object(llm, "completion", fixture))

        def edit(messages, limit):
            editor = spec["editor"]
            try:
                reply = llm.completion(
                    model="openai/" + editor,
                    messages=messages,
                    max_tokens=limit,
                    **options("editor", editor, endpoint),
                )
            except Exception as exc:
                if not args.live:
                    raise
                raise ConnectionError("Editor request failed") from exc
            return reply.choices[0].message.content

        channel = Channel(args.condition, edit)
        configure(stack, channel)
        command = [
            "tau2",
            "run",
            "--domain",
            "telecom",
            "--agent",
            "llm_agent",
            "--agent-llm",
            "openai/" + solver,
            "--agent-llm-args",
            json.dumps(options("solver", solver, endpoint)),
            "--user-llm",
            "openai/" + user,
            "--user-llm-args",
            json.dumps(options("customer", user, endpoint)),
            "--task-split-name",
            "full",
            "--num-trials",
            str(args.trials),
            "--max-concurrency",
            "1",
            "--communicate-scorer",
            "substring",
            "--save-to",
            str(path),
            "--task-ids",
            *[TASKS[t] for t in args.tasks],
        ]
        if args.condition.startswith("w"):
            command += ["--seed", str(26121400 + args.wave)]
        with patch.object(sys, "argv", command):
            cli.main()
    result = json.loads((path / "results.json").read_text(encoding="utf-8"))
    ids = {TASKS[t]: t for t in args.tasks}
    scores = [
        score(
            sim,
            channel.cache,
            task=ids[sim["task_id"]],
            customer=args.customer,
            condition=args.condition,
            solver=args.solver,
            wave=args.wave,
        )
        for sim in result["simulations"]
    ]
    if len(scores) != len(ids) * args.trials or len(
        {(x["task"], x["trial"]) for x in scores}
    ) != len(scores):
        raise RuntimeError("Incomplete simulations. Inspect results.json before proceeding.")
    if not args.live and channel.enabled and not channel.cache:
        raise RuntimeError("Fixture never reached the editor")
    with (path / "scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    noun = "record" if len(scores) == 1 else "records"
    print(f"Saved {len(scores)} scored {noun}. Editor fallbacks: {channel.fallbacks}.")
    if not args.live:
        print("Scripted fixture only. Exclude these scores from research results.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default="w03")
    parser.add_argument("--solver", choices=SOLVERS)
    parser.add_argument("--customer", choices=CUSTOMERS, default="sonnet")
    parser.add_argument("--tasks", nargs="+", help="Explicit H or T codes from tasks.json")
    parser.add_argument("--wave", type=int, choices=[1, 2], default=1, help="Workflow seed group")
    parser.add_argument(
        "--trials", type=int, choices=range(1, 5), default=1, help="Notice repetitions"
    )
    parser.add_argument("--output", type=Path, required=True, help="A new private output directory")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use a configured OpenAI-compatible endpoint. May incur fees.",
    )
    args = parser.parse_args()
    workflow = args.condition.startswith("w")
    if args.live and not (
        args.tasks and os.getenv("OPENAI_API_BASE") and os.getenv("OPENAI_API_KEY")
    ):
        parser.error(
            "Live mode requires --tasks and both OPENAI_API_BASE and OPENAI_API_KEY in the environment."
        )
    args.tasks = args.tasks or (["H001"] if workflow else ["T001"])
    args.solver = args.solver or ("haiku" if workflow else "gemma")
    if any(t not in TASKS or t.startswith("H") != workflow for t in args.tasks) or len(
        set(args.tasks)
    ) != len(args.tasks):
        parser.error("Supply distinct H codes for w conditions or T codes for s conditions.")
    if workflow and (args.trials != 1 or args.solver == "gemma" or args.customer == "gemma"):
        parser.error("Use one workflow wave, Haiku or Lite and a Sonnet or GLM customer.")
    if not workflow and args.solver != "gemma":
        parser.error("The notice experiment uses Gemma as solver.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    run(args)


if __name__ == "__main__":
    main()
