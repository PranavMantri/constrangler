"""Score EvalPerf runs (turns.py --dataset evalperf): correctness + measured efficiency on the large input.

For every solution (model's own tests stripped, as in score_turns.py):
  ok        : passes HumanEval+ / MBPP+ correctness tests
  perf_cpu  : CPU seconds to run the solution on EvalPerf's performance-stressing input (pe_input)
  perf_mb   : peak memory (MB) during that run
  in_budget : ok and perf_cpu < 1 s and perf_mb < 50 MB  (the budget stated in the res_budget prompt)
  speedup   : cpu time of EvalPerf's slowest reference / this solution's cpu time (same sandbox), so >1 = faster
All programs run in the no-network, non-root e2json-sandbox container, 4 at a time.
usage: python score_perf.py results/perf_*.jsonl
"""
import json, os, sys, tempfile, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from datasets import load_dataset
from score_turns import extract_code, keep_definitions, paired

RUNNER = r'''
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
LIMIT = float(os.environ.get("LIMIT", "20"))
def run(f):
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "/w/" + f], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd="/tmp")
    while True:
        pid, status, ru = os.wait4(p.pid, os.WNOHANG)
        if pid:
            return f[:-3], {"ok": os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, "mb": ru.ru_maxrss / 1024,
                            "cpu": ru.ru_utime + ru.ru_stime, "wall": time.time() - t0}
        if time.time() - t0 > LIMIT:
            p.kill(); _, status, ru = os.wait4(p.pid, 0)
            return f[:-3], {"ok": False, "mb": ru.ru_maxrss / 1024, "cpu": ru.ru_utime + ru.ru_stime, "wall": LIMIT, "timeout": True}
        time.sleep(0.003)
files = sorted(f for f in os.listdir("/w") if f.endswith(".py"))
with ThreadPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
    print(json.dumps(dict(ex.map(run, files))))
'''

HARNESS = '''
import json, copy
_args = json.load(open("/w/{inp}"))
for _rep in range(REPS):  # repeated in-process to reduce timing noise; CPU time is divided by REPS
    for _a in copy.deepcopy(_args):
        {ep}(*_a)
'''.replace("REPS", "3")
REPS = 3


def run_batch(progs, inputs, limit=20):
    """progs: {name: code}; inputs: {filename: json-string}. Returns {name: result}."""
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o755)
        for n, c in progs.items():
            Path(d, n + ".py").write_text(c); os.chmod(Path(d, n + ".py"), 0o644)
        for n, s in inputs.items():
            Path(d, n).write_text(s); os.chmod(Path(d, n), 0o644)
        out = subprocess.run(["docker", "run", "--rm", "--network", "none", "--memory", "12g", "--cpus", "10",
                              "--pids-limit", "1024", "-e", f"LIMIT={limit}", "-v", f"{d}:/w:ro", "e2json-sandbox",
                              "python", "-c", RUNNER], capture_output=True, text=True, timeout=7200)
        return json.loads(out.stdout.strip().splitlines()[-1])


def main(files):
    rows, seen = [], set()
    for f in files:
        for l in open(f):
            r = json.loads(l); k = (r["model"], r["arm"], r["id"], r["think"], r.get("seed", 0))
            if k not in seen: seen.add(k); rows.append(r)
    perf = {x["task_id"]: x for x in load_dataset("evalplus/evalperf", split="test")}
    he = {x["task_id"]: x for x in load_dataset("evalplus/humanevalplus", split="test")}
    mb = {f"Mbpp/{x['task_id']}": x for x in load_dataset("evalplus/mbppplus", split="test")}
    inputs = {f"in_{i}.json": perf[t]["pe_input"] for i, t in enumerate(perf)}
    inp_name = {t: f"in_{i}.json" for i, t in enumerate(perf)}
    progs = {}
    for i, r in enumerate(rows):
        t, ep = r["id"], r["entry_point"]
        code = keep_definitions(extract_code(r.get("text", "")))
        if t.startswith("HumanEval"):
            if f"def {ep}" not in code: code = he[t]["prompt"] + "\n" + code
            progs[f"c{i:05d}"] = code + "\n\n" + he[t]["test"] + f"\n\ncheck({ep})\n"
        else:
            progs[f"c{i:05d}"] = code + "\n\n" + mb[t]["test"] + "\n"
        progs[f"p{i:05d}"] = code + HARNESS.format(inp=inp_name[t], ep=ep)
    # references: slowest and fastest EvalPerf reference per task, measured in the same sandbox
    for t, x in perf.items():
        refs = x["reference"]
        progs[f"rs_{inp_name[t][3:-5]}"] = refs[0] + HARNESS.format(inp=inp_name[t], ep=x["entry_point"])
        progs[f"rf_{inp_name[t][3:-5]}"] = refs[-1] + HARNESS.format(inp=inp_name[t], ep=x["entry_point"])
    res = run_batch(progs, inputs)
    for i, r in enumerate(rows):
        c, p = res.get(f"c{i:05d}", {}), res.get(f"p{i:05d}", {})
        k = inp_name[r["id"]][3:-5]
        slow = res.get(f"rs_{k}", {}).get("cpu"); slow = slow / REPS if slow else slow
        r["ok"] = bool(c.get("ok"))
        r["perf_ok"] = bool(p.get("ok"))
        if p.get("cpu") is not None: p["cpu"] = p["cpu"] / REPS
        r["perf_cpu"] = p.get("cpu"); r["perf_mb"] = p.get("mb"); r["perf_timeout"] = bool(p.get("timeout"))
        r["ref_slow_cpu"] = slow; r["ref_fast_cpu"] = (res.get(f"rf_{k}", {}).get("cpu") or 0) / REPS
        r["speedup_vs_slow_ref"] = (slow / p["cpu"]) if (r["perf_ok"] and slow and p.get("cpu")) else None
        r["in_budget"] = r["ok"] and r["perf_ok"] and p.get("cpu", 99) < 1.0 and p.get("mb", 999) < 50
    df = pd.DataFrame(rows); df.to_json("results/perf_scored.jsonl", orient="records", lines=True)
    out = []
    for (model, think), g in df.groupby(["model", "think"]):
        for arm, ga in g.groupby("arm"):
            both = ga[ga.ok & ga.perf_ok]
            out.append({"model": model.split("/")[-1], "thinking": "on" if think else "off", "condition": arm, "n": len(ga),
                        "correct%": round(ga.ok.mean() * 100, 1),
                        "vs base (pp)": "" if arm == "oneshot" else paired(g, "oneshot", arm),
                        "in budget%": round(ga.in_budget.mean() * 100, 1),
                        "vs base budget (pp)": "" if arm == "oneshot" else paired(g, "oneshot", arm, col="in_budget"),
                        "median cpu s (correct)": round(both.perf_cpu.median(), 3) if len(both) else None,
                        "median MB (correct)": round(both.perf_mb.median(), 1) if len(both) else None,
                        "median speedup vs slow ref": round(both.speedup_vs_slow_ref.median(), 2) if len(both) else None,
                        "perf timeouts%": round(ga.perf_timeout.mean() * 100, 1)})
    rep = pd.DataFrame(out); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20)
    print(rep.to_string(index=False)); rep.to_csv("results/perf_report.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
