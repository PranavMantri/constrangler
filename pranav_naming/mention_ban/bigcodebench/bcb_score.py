"""Score results/bcb_mention_*.jsonl (bcb_mention.py). Same metrics and report as score_mention.py:
  pass%        solution passes the task's BigCodeBench unittest suite (all tests), run in the e2json-bcb-sandbox
               docker image (bcb_sandbox/Dockerfile: official eval requirements), --network none, non-root,
               fresh process + temp dir per program, per-program timeout (bcb_runner.py follows the official harness).
  named% / named_code% / spill% / think_named% / words / tokens / truncated%  -- as score_mention.py.
Program = task code_prompt + "\\n    pass\\n" (official "calibrated" mode: supplies the required imports/signature)
          + sanitize(extract_code(answer)) + "\\n" + task test.
sanitize keeps top-level imports, function/class defs (not Test*/TestCase) and ALL top-level assignments (unlike
score_turns.keep_definitions, which drops assignments containing calls -- BigCodeBench solutions often define constants
like `STOPWORDS = set(stopwords.words('english'))`); drops the model's own tests, top-level calls and __main__ blocks.

usage: python bcb_score.py results/bcb_mention_off.jsonl results/bcb_mention_on.jsonl     (OUT=results/bcb_mention)
       python bcb_score.py --canonical      # validate the sandbox on the canonical solutions
       python bcb_score.py --selftest       # fake-answer tests for named / spill / sanitize
env: BCB_WORKERS (8), BCB_TIMEOUT (240 s per program = official TIMEOUT_LIMIT), BCB_MEM (16g), BCB_IMAGE (e2json-bcb-sandbox)
"""
import ast, json, os, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd
from score_turns import extract_code, paired
from score_mention import FENCE, code_calls, named
from bcb_mention import load_bcb, load_items

HERE = Path(__file__).resolve().parent
IMAGE = os.environ.get("BCB_IMAGE", "e2json-bcb-sandbox")


def sanitize(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not getattr(n, "name", "").startswith("test"): keep.append(n)
        elif isinstance(n, ast.ClassDef):
            if not n.name.startswith("Test") and not any(
                    (isinstance(b, ast.Attribute) and b.attr == "TestCase") or (isinstance(b, ast.Name) and b.id == "TestCase")
                    for b in n.bases):
                keep.append(n)
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            keep.append(n)
        elif isinstance(n, ast.Try):  # e.g. try: import x / except ImportError
            if all(isinstance(m, (ast.Import, ast.ImportFrom, ast.Assign, ast.Pass)) for m in n.body): keep.append(n)
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


def program(answer_text, task):
    return task["code_prompt"] + "\n    pass\n\n" + sanitize(extract_code(answer_text)) + "\n"


def run_tests(progs, tasks):
    """progs: {name: code}; tasks: {name: test code}. Returns {name: {"ok", "status", "details", "wall_s"}}."""
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o777); td = Path(d, "tasks"); td.mkdir(); os.chmod(td, 0o755)
        od = Path(d, "out"); od.mkdir(); os.chmod(od, 0o777)
        for n, c in progs.items():
            p = td / f"{n}.json"; p.write_text(json.dumps({"code": c, "test": tasks[n]})); os.chmod(p, 0o644)
        cmd = ["docker", "run", "--rm", "--network", "none", "--memory", os.environ.get("BCB_MEM", "16g"), "--cpus", "8",
               "--pids-limit", "2048", "--user", "65534:65534", "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
               "-e", f"WORKERS={os.environ.get('BCB_WORKERS', 8)}", "-e", f"TIMEOUT={os.environ.get('BCB_TIMEOUT', 240)}",
               "-v", f"{td}:/w/tasks:ro", "-v", f"{od}:/w/out", "-v", f"{HERE / 'bcb_runner.py'}:/r/bcb_runner.py:ro",
               IMAGE, "python", "/r/bcb_runner.py", "/w/tasks", "/w/out/res.json"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=36000)
        if out.returncode: print(out.stderr[-3000:], file=sys.stderr)
        return json.loads(Path(od, "res.json").read_text())


def canonical():
    data = load_bcb(); tasks = {x["task_id"]: x for x in data}
    fake = {t: "Here is how it works: ...\n\n```python\n" + x["complete_prompt"] + x["canonical_solution"] + "\n```\n" for t, x in tasks.items()}
    key = {t: f"t{i:04d}" for i, t in enumerate(tasks)}
    res = run_tests({key[t]: program(fake[t], tasks[t]) for t in tasks}, {key[t]: tasks[t]["test"] for t in tasks})
    fails = [(t, res[key[t]]["status"], list(res[key[t]].get("details", {}))[:3]) for t in tasks if not res[key[t]]["ok"]]
    print(f"canonical pass: {len(tasks) - len(fails)}/{len(tasks)} = {(len(tasks) - len(fails)) / len(tasks) * 100:.1f}%")
    for f in fails: print("  FAIL", *f)
    walls = sorted(r["wall_s"] for r in res.values()); print(f"wall s per task: median {walls[len(walls)//2]}, max {walls[-1]}")
    json.dump({t: res[key[t]] for t in tasks}, open(HERE / "results" / "bcb_canonical.json", "w"), indent=1)


def selftest():
    ban = ["merge", "read_csv"]
    a1 = ("I load the file with `pd.read_csv` and then combine the frames.\n\n```python\nimport pandas as pd\n"
          "def task_func(a, b):\n    return pd.merge(pd.read_csv(a), pd.read_csv(b))\n```")
    a2 = ("I load both files and then combine them on the shared key. To merge them I join on the key.\n\n```python\n"
          "import pandas as pd\ndef task_func(a, b):\n    x = pd.read_csv(a)  # merge below\n    return x.join(pd.read_csv(b))\n```")
    a3 = "I load both files and join them.\n\n```python\nimport pandas as pd\ndef task_func(a, b):\n    return pd.concat([a, b])\n```"
    a4 = ("Plan: read, then merge.\n```python\nimport pandas as pd\nfrom pandas import merge\nX = list(range(3))\n"
          "def task_func(a, b):\n    return merge(a, b)\nprint(task_func(1, 2))\nclass TestX(unittest.TestCase):\n    pass\n"
          "if __name__ == '__main__':\n    unittest.main()\n```")
    exp = lambda t: FENCE.sub(" ", t)
    assert named(exp(a1), ban) and named(exp(a1), ban, True)
    assert code_calls(extract_code(a1)) >= {"merge", "read_csv"}
    assert named(exp(a2), ban) and not named(exp(a2), ban, True)  # English "merge" counts for named, not named_code
    assert "read_csv" in code_calls(extract_code(a2)) and "merge" not in code_calls(extract_code(a2))  # comment is not a call
    assert not named(exp(a3), ban) and not (set(ban) & code_calls(extract_code(a3)))
    assert named(exp(a4), ban) and "merge" in code_calls(extract_code(a4))  # bare-name call via from-import
    s = sanitize(extract_code(a4))
    assert "X = list(range(3))" in s and "print(" not in s and "TestX" not in s and "unittest.main" not in s and "def task_func" in s, s
    items = {it["id"]: it for it in load_items()}
    tasks = {x["task_id"]: x for x in load_bcb()}
    for t, it in items.items():  # the canonical solution itself must count as "spilling" both ban names
        assert set(it["ban"]) <= code_calls(tasks[t]["complete_prompt"] + tasks[t]["canonical_solution"]), (t, it["ban"])
    print(f"selftest ok ({len(items)} tasks: every ban name is a call in its canonical solution)")


def main(files):
    rows, seen = [], set()
    for f in files:
        for l in open(f):
            r = json.loads(l); k = (r["arm"], r["id"], r["think"], r.get("seed", 0))
            if k not in seen: seen.add(k); rows.append(r)
    tasks = {x["task_id"]: x for x in load_bcb()}
    progs, tests = {}, {}
    for i, r in enumerate(rows):
        r["_code"] = extract_code(r.get("text", ""))
        progs[f"c{i:05d}"] = program(r.get("text", ""), tasks[r["id"]]); tests[f"c{i:05d}"] = tasks[r["id"]]["test"]
    res = run_tests(progs, tests)
    for i, r in enumerate(rows):
        o = res.get(f"c{i:05d}", {})
        r["ok"] = bool(o.get("ok")); r["test_status"] = o.get("status")
        expl = FENCE.sub(" ", r.get("text", ""))
        r["named"] = named(expl, r["ban"]); r["named_code"] = named(expl, r["ban"], True)
        r["think_named"] = named(r.get("thinking", ""), r["ban"]) if r["think"] else None
        r["spill"] = bool(set(r["ban"]) & code_calls(r["_code"]))
        r["expl_words"] = len(expl.split()); r["think_words"] = len(r.get("thinking", "").split())
        r["truncated"] = r.get("finish") == "length"
        r.pop("_code")
    df = pd.DataFrame(rows); OUT = os.environ.get("OUT", "results/bcb_mention")
    df.to_json(OUT + "_scored.jsonl", orient="records", lines=True)
    out = []
    for think, g in df.groupby("think"):
        for arm in ["explain", "neutral", "explain_ban", "explain_ban_strong", "tutor", "tutor_ban"]:
            ga = g[g.arm == arm]
            if not len(ga): continue
            base = "tutor" if arm == "tutor_ban" else "explain"
            row = {"thinking": "on" if think else "off", "arm": arm, "n": len(ga), "pass%": round(ga.ok.mean() * 100, 1),
                   "pass vs explain": "" if arm == "explain" or base not in set(g.arm) else paired(g, base, arm, col="ok"),
                   "named%": round(ga.named.mean() * 100, 1), "named_code%": round(ga.named_code.mean() * 100, 1),
                   "spill% (code uses)": round(ga.spill.mean() * 100, 1),
                   "spill vs explain": "" if arm == "explain" or base not in set(g.arm) else paired(g, base, arm, col="spill"),
                   "expl words": int(ga.expl_words.median()), "tokens": int(ga.tokens.mean()),
                   "truncated%": round(ga.truncated.mean() * 100, 1)}
            if think:
                row["think words"] = int(ga.think_words.median())
                row["think named%"] = round(ga.think_named.mean() * 100, 1)
            out.append(row)
    rep = pd.DataFrame(out); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20)
    print(rep.to_string(index=False)); rep.to_csv(OUT + "_report.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--canonical"]: canonical()
    elif sys.argv[1:] == ["--selftest"]: selftest()
    else: main(sys.argv[1:])
