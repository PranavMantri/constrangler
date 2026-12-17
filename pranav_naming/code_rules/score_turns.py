"""Score results/turns_*.jsonl.
Code: run each extracted solution against HumanEval+ tests inside a no-network, non-root Docker container
(image e2json-sandbox = python:3.12-slim + numpy), 15 s per program. MATH: math-verify as in grade.py.
Reports pass rate per (thinking, condition) with paired bootstrap 95% CI vs the baseline, plus rule-following checks.
usage: python score_turns.py results/turns_on.jsonl results/turns_off.jsonl
"""
import json, re, subprocess, sys, tempfile, os
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset
from grade import correct, lenient_extract

RUNNER = r'''
import json, os, subprocess, sys, time, signal
res = {}
for f in sorted(os.listdir("/w")):
    if not f.endswith(".py"): continue
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "/w/" + f], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd="/tmp")
    ok = False; ru = None
    while True:
        pid, status, ru = os.wait4(p.pid, os.WNOHANG)
        if pid: ok = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0; break
        if time.time() - t0 > 15:
            p.kill(); _, status, ru = os.wait4(p.pid, 0); ok = False; break
        time.sleep(0.005)
    res[f[:-3]] = {"ok": ok, "maxrss_kb": ru.ru_maxrss, "cpu_s": round(ru.ru_utime + ru.ru_stime, 4), "wall_s": round(time.time() - t0, 3)}
print(json.dumps(res))
'''
THE = re.compile(r"\bthe\b", re.I)


import ast


def keep_definitions(code):
    """Keep only imports, function/class definitions and simple top-level assignments; drop the model's own
    tests (TestCase classes, test_* functions, asserts, unittest.main(), __main__ blocks, top-level calls).
    Applied to every condition, so all are scored the same way."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            keep.append(n)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("test"):
            keep.append(n)
        elif isinstance(n, ast.ClassDef) and not any(
                (isinstance(b, ast.Attribute) and b.attr == "TestCase") or (isinstance(b, ast.Name) and b.id == "TestCase")
                for b in n.bases) and not n.name.startswith("Test"):
            keep.append(n)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)) and not any(isinstance(x, ast.Call) for x in ast.walk(n)):
            keep.append(n)
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        # prefer the last block that defines a function (tests-first answers end with the function or contain both)
        defs = [b for b in blocks if "def " in b]
        return "\n\n".join(defs) if defs else blocks[-1]
    return text


def run_code(rows, tests):
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o755)
        for i, r in enumerate(rows):
            t = tests[r["id"]]
            code = keep_definitions(extract_code(r.get("text", "")))
            if f"def {r['entry_point']}" not in code:
                code = t["prompt"] + "\n" + code
            prog = code + "\n\n" + t["test"] + f"\n\ncheck({r['entry_point']})\n"
            Path(d, f"p{i:05d}.py").write_text(prog); os.chmod(Path(d, f"p{i:05d}.py"), 0o644)
        Path(d, "runner.txt").write_text(RUNNER)
        out = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "4g", "--cpus", "8",
                              "--pids-limit", "512", "-v", f"{d}:/w:ro", "e2json-sandbox", "python", "-c", RUNNER],
                             capture_output=True, text=True, timeout=3600)
        res = json.loads(out.stdout.strip().splitlines()[-1])
    return [res.get(f"p{i:05d}", {"ok": False}) for i in range(len(rows))]


def paired(df, base, arm, col="ok", B=5000):
    p = df.assign(**{col: df[col].astype(float)}).pivot_table(index="id", columns="arm", values=col, aggfunc="mean")[[base, arm]].dropna()
    d = (p[arm] - p[base]).to_numpy(); bs = np.random.default_rng(0).choice(d, (B, len(d))).mean(1)
    return f"{d.mean()*100:+.1f} [{np.percentile(bs,2.5)*100:+.1f}, {np.percentile(bs,97.5)*100:+.1f}]"


def main(files):
    rows, seen = [], set()
    for f in files:
        for l in open(f):
            r = json.loads(l); k = (r["kind"], r["arm"], r["id"], r["think"])
            if k not in seen: seen.add(k); rows.append(r)  # drop duplicates from overlapping runners
    tests = {x["task_id"]: x for x in load_dataset("evalplus/humanevalplus", split="test")}
    code = [r for r in rows if r["kind"] == "code"]
    outs = run_code(code, tests)
    for r, o in zip(code, outs):
        r["ok"] = o["ok"]; r["maxrss_mb"] = o.get("maxrss_kb", 0) / 1024; r["cpu_s"] = o.get("cpu_s"); r["wall_s"] = o.get("wall_s")
        c = extract_code(r.get("text", ""))
        r["uses_threads"] = bool(re.search(r"\b(threading|multiprocessing|concurrent\.futures)\b", c))
        r["n_imports"] = len(re.findall(r"^\s*(?:import|from)\s+\w+", c, re.M))
    for r in rows:
        if r["kind"] == "math":
            r["ok"] = correct(lenient_extract(r.get("text", "")), r["gold"])
        r["the_in_answer"] = bool(THE.search(r.get("text", "")))
        r["the_in_thinking"] = bool(THE.search(r.get("thinking", "")))
        r["truncated"] = r.get("finish") == "length"
        r["plan_has_code"] = "```" in r.get("turn1_plan", "") if r["arm"] in ("plan_drop", "plan_keep") else None
    df = pd.DataFrame(rows); df.to_json("results/turns_scored.jsonl", orient="records", lines=True)
    out = []
    for (kind, think), g in df.groupby(["kind", "think"]):
        base = "oneshot" if kind == "code" else "base"
        for arm, ga in g.groupby("arm"):
            row = {"task": kind, "thinking": "on" if think else "off", "condition": arm, "n": len(ga),
                   "pass%": round(ga.ok.mean() * 100, 1), "vs base (pp, 95% CI)": "" if arm == base else paired(g, base, arm),
                   "truncated%": round(ga.truncated.mean() * 100, 1), "tokens": int(ga.tokens.mean())}
            if arm == "ban_the":
                row["'the' in answer%"] = round(ga.the_in_answer.mean() * 100, 1)
                row["'the' in thinking%"] = round(ga.the_in_thinking.mean() * 100, 1)
            if kind == "code" and "maxrss_mb" in ga:
                okg = ga[ga.ok]
                row["peak MB (passing)"] = round(okg.maxrss_mb.median(), 1) if len(okg) else None
                row["cpu s (passing)"] = round(okg.cpu_s.median(), 3) if len(okg) else None
                row["imports"] = round(ga.n_imports.mean(), 2); row["threads%"] = round(ga.uses_threads.mean() * 100, 1)
                row["think words"] = int(ga.thinking.fillna("").str.split().str.len().median())
            if arm in ("plan_drop", "plan_keep"):
                row["plan contained code%"] = round(ga.plan_has_code.mean() * 100, 1)
            out.append(row)
    rep = pd.DataFrame(out); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(rep.to_string(index=False)); rep.to_csv("results/turns_report.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
