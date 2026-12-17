"""Paired SWE-bench Verified repair study. Run from a Linux Docker host."""
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evaluator_only" / "verified.json"
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
ISSUES = MANIFEST["issues"]
if hashlib.sha256(DATA.read_bytes()).hexdigest()!=MANIFEST["evaluator_sha256"]:
    raise RuntimeError("Frozen evaluator dataset mismatch")
MODEL = "zai-org/glm-5.2-maas"
RUN = ROOT / "runs/v4_vertex"
BLOCK = r"```mswea_bash_command\s*\n(.*?)\n```"
STEP_LIMIT = 50
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git diff --binary HEAD"
os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "1"



def put(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def output(*args):
    return subprocess.check_output(args, text=True, timeout=120).strip()


def setup(arm):
    base = yaml.safe_load((builtin_config_dir / "benchmarks/swebench.yaml").read_text())
    text = yaml.safe_load((builtin_config_dir / "mini_textbased.yaml").read_text())
    from protocol import rule as build_rule
    rule = build_rule(arm)
    agent = dict(system_template="You repair repository issues using one shell command per reply. "
                 + rule + "\nAfter the note, give exactly one fenced block:\n"
                 "```mswea_bash_command\nyour shell command\n```",
                 instance_template="Fix this issue in the repository:\n{{task}}\n"
                 "Inspect files, edit source and verify your change. Each command starts in /testbed. "
                 "Track intended new source files with git add -N. Keep tests and diagnostics out of "
                 "your patch. To submit, use this exact command:\n" + SUBMIT,
                 step_limit=STEP_LIMIT, cost_limit=0, wall_time_limit_seconds=1800)
    model = dict(model_name="openai/" + MODEL, cost_tracking="ignore_errors",
                 observation_template=text["model"]["observation_template"],
                 format_error_template="Return exactly one complete mswea_bash_command block after your work note.",
                 model_kwargs=dict(api_base="https://openrouter.ai/api/v1", temperature=0.6,
                                   extra_body={"reasoning":{"enabled":False},
                                               "provider":{"require_parameters":True}},
                                   seed=4705, max_tokens=1024, timeout=120, num_retries=0))
    env = {k:v for k,v in base["environment"].items() if k != "environment_class"}
    env["run_args"] = ["--rm", "--network", "none"]
    return agent, model, env


def turns(traj, arm):
    rows = []
    for msg in traj["messages"]:
        ex = msg.get("extra", {})
        rejected = ex.get("interrupt_type") == "FormatError"
        if msg["role"] != "assistant" and not rejected:
            continue
        raw = (ex.get("model_response") if rejected else msg.get("content")) or ""
        note = raw.split("```mswea_bash_command", 1)[0].strip()
        blocks = list(re.finditer(BLOCK, raw, re.S))
        valid = None  # Axis measurements are derived in audit.py and report.py.
        response = ex.get("response", {})
        if not isinstance(response, dict):
            response = {}
        choice = (response.get("choices") or [{}])[0]
        usage = response.get("usage") or {}
        rows.append(dict(turn=len(rows)+1, action_valid=not rejected, strict=valid,
                         words=len(note.split()), finish=choice.get("finish_reason"),
                         input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens")))
    return rows


def evaluate(path, issue, pred, name):
    args = [sys.executable, "-m", "swebench.harness.run_evaluation", "--dataset_name", str(DATA),
            "--instance_ids", issue, "--predictions_path", pred, "--max_workers", "1",
            "--run_id", "study", "--timeout", "1200"]
    with (path / "evaluation.log").open("a") as log:
        subprocess.run(args, cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=2700)
    report = json.loads((path / f"{name}.study.json").read_text())
    if issue in report["resolved_ids"]:
        return 1
    if issue in report["unresolved_ids"]:
        return 0
    raise RuntimeError(f"Unscored evaluator outcome in {path}. See evaluation.log.")


def freeze(path, obj):
    if path.exists() and json.loads(path.read_text()) != obj:
        raise RuntimeError(f"Configuration drift at {path}. Use a new study directory.")
    put(path, obj)


def task_image(issue):
    tag = "swebench/sweb.eval.x86_64." + issue["instance_id"].replace("__","_1776_") + ":latest"
    if subprocess.run(["docker","image","inspect",tag],capture_output=True).returncode:
        subprocess.run(["docker","pull",tag],check=True,timeout=1800)
    digest = output("docker","image","inspect","--format","{{.Id}}",tag)
    freeze(RUN / (issue["instance_id"] + ".image.json"), dict(tag=tag,digest=digest))
    return digest


def play(issue, arm, image):
    iid = issue["instance_id"]
    dest = RUN / iid / arm
    dest.mkdir(parents=True,exist_ok=True)
    result = dest / "result.json"
    if result.exists():
        return json.loads(result.read_text())
    traj = dest / "trajectory.json"
    ac, mc, ec = setup(arm)
    if not (dest/"generation.json").exists():
        if traj.exists() or (dest/"started.json").exists():
            res = dict(model=MODEL, instance_id=iid, arm=arm, success=None,
                       official=False, exit="InterruptedGeneration")
            put(result, res)
            return res
        env = DockerEnvironment(image=image, **ec)
        try:
            head = env.execute({"command":"git log -1 --format='%H%n%P%n%s'"})
            tip = head["output"].strip().splitlines()
            base = issue["base_commit"]
            if not (tip and (tip[0] == base or tip[1:] == [base, "SWE-bench"])):
                raise RuntimeError(f"Repository mismatch: {head}")
            agent = DefaultAgent(LitellmTextbasedModel(**mc),env,output_path=traj,**ac)
            put(dest/"started.json",dict(start=time.time()))
            start = time.monotonic()
            info = agent.run(issue["problem_statement"])
            put(dest/"generation.json",dict(exit=info["exit_status"],elapsed=time.monotonic()-start))
        finally:
            env.cleanup()
            env.container_id = None
    gen = json.loads((dest/"generation.json").read_text())
    t = json.loads(traj.read_text())
    turn_rows = turns(t, arm)
    put(dest/"turns.json",turn_rows)
    patch = t["info"]["submission"] or ""
    status = gen["exit"]
    if status not in {"Submitted","LimitsExceeded","RepeatedFormatError","TimeExceeded"}:
        raise RuntimeError(f"Unscored agent exit {status} in {dest}")
    name = arm.lower()
    fp = dest / "prediction.jsonl"
    fp.write_text(json.dumps(dict(instance_id=iid,model_patch=patch,model_name_or_path=name))+"\n")
    score = evaluate(dest,iid,str(fp),name) if patch.strip() else 0
    res = dict(model=MODEL,instance_id=iid,arm=arm,success=score,official=bool(patch.strip()),
               patch=bool(patch.strip()),exit=status,seconds=gen["elapsed"],steps=len(turn_rows),
               valid=sum(t["action_valid"] for t in turn_rows),
               strict=None)
    for k in ("input_tokens","output_tokens"):
        values=[t[k] for t in turn_rows]
        res[k]=sum(values) if values and all(isinstance(v,(int,float)) for v in values) else None
    res["visible_words"]=sum(t["words"] for t in turn_rows)
    res["recorded_cost_usd"]=t.get("info",{}).get("model_stats",{}).get("instance_cost")
    put(result,res)
    return res


