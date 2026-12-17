"""Offline grader for the intake coding task bank.

    expected(task, flags)            -> list of expected outputs
    grade(code_str, task, flags, isolated=True) -> dict with pass, n_pass, n_total, error,
                                        by_switch (plus by_switch_only, failed)

The submitted code is untrusted text. It never runs in this process. It runs
in a child `python3 -I -S` process with a temp dir as cwd, a wall-clock
timeout, a CPU limit of 5 s and an address-space limit of 512 MB.
Standard library only. Resource limits do not isolate untrusted programs.
Use this optional grader only inside a disposable environment without network
access, credentials or host mounts. The analysis never invokes this runner.
"""

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile

PYTHON = sys.executable or "python3"
CPU_SECONDS = 5
MEMORY_BYTES = 512 * 1024 * 1024
FLOAT_TOL = 1e-6

# Runs inside the child process. It sets the limits first, hides stdin,
# stdout and stderr from the submission, then prints one JSON line per input.
_RUNNER = r"""
import json, os, sys

def _main():
    data = json.loads(sys.stdin.read())
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (data["cpu"], data["cpu"]))
        resource.setrlimit(resource.RLIMIT_AS, (data["mem"], data["mem"]))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    out = os.fdopen(os.dup(1), "w")
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    sys.stdin = open(os.devnull)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    tag = data["tag"]

    def emit(obj):
        out.write(tag + json.dumps(obj) + "\n")
        out.flush()

    def describe(e):
        return (type(e).__name__ + ": " + str(e))[:300]

    ns = {"__name__": "submission"}
    try:
        exec(compile(data["code"], "<submission>", "exec"), ns)
    except BaseException as e:
        emit({"load_error": describe(e)})
        return
    fn = ns.get(data["func"])
    if not callable(fn):
        emit({"load_error": "function %s is not defined" % data["func"]})
        return
    for i, raw in enumerate(data["inputs"]):
        try:
            args = json.loads(raw)
            result = fn(*args)
            def _conv(o):   # added by the study lead 09:16 UTC: a Decimal or Fraction result counts as its float value
                import decimal, fractions
                if isinstance(o, (decimal.Decimal, fractions.Fraction)): return float(o)
                if isinstance(o, (set, frozenset)): return sorted(o)
                raise TypeError("Object of type %s is not JSON serializable" % type(o).__name__)
            text = json.dumps(result, allow_nan=False, default=_conv)
            emit({"i": i, "ok": True, "out": json.loads(text)})
        except BaseException as e:
            emit({"i": i, "ok": False, "err": describe(e)})

_main()
"""


def _run(code, func, inputs, timeout):
    """Run code in a child process and call func on each input.

    Returns (load_error, results). results[i] is {"ok": True, "out": value},
    {"ok": False, "err": text}, or None if the child died before input i.
    """
    tag = "@@" + secrets.token_hex(8) + "@@"
    payload = json.dumps(
        {
            "code": code,
            "func": func,
            "tag": tag,
            "inputs": [json.dumps(list(args)) for args in inputs],
            "cpu": CPU_SECONDS,
            "mem": MEMORY_BYTES,
        }
    )
    results = [None] * len(inputs)
    load_error = None
    with tempfile.TemporaryDirectory(prefix="intake_grade_") as tmp:
        proc = subprocess.Popen(
            [PYTHON, "-I", "-S", "-c", _RUNNER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=tmp,
            env={"PATH": "/usr/bin:/bin", "HOME": tmp, "TMPDIR": tmp},
            start_new_session=True,
        )
        timed_out = False
        try:
            out, _ = proc.communicate(payload.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            out = b""
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        if timed_out:
            try:
                out, _ = proc.communicate(timeout=5)
            except Exception:
                out = b""
        returncode = proc.returncode
    for line in out.decode("utf-8", "replace").splitlines():
        if not line.startswith(tag):
            continue
        try:
            msg = json.loads(line[len(tag) :])
        except ValueError:
            continue
        if "load_error" in msg:
            load_error = msg["load_error"]
        elif isinstance(msg.get("i"), int) and 0 <= msg["i"] < len(results):
            results[msg["i"]] = msg
    if load_error is None and any(r is None for r in results):
        if timed_out:
            reason = "timeout after %s s" % timeout
        elif returncode is not None and returncode < 0:
            reason = "killed by signal %d (CPU or memory limit)" % -returncode
        else:
            reason = "process stopped early (exit code %s)" % returncode
        results = [
            r if r is not None else {"ok": False, "err": reason, "dead": True} for r in results
        ]
    return load_error, results


def same(a, b):
    """Equality after a JSON round trip; numbers match within FLOAT_TOL."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        try:
            return abs(a - b) <= FLOAT_TOL
        except OverflowError:
            return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if type(a) is not type(b):
        return False
    return a == b


def _keys(task):
    return [s["key"] for s in task["switches"]]


def _norm_flags(task, flags):
    out = {}
    for k in _keys(task):
        v = flags[k]
        if v not in ("default", "alt"):
            raise ValueError("flag %r must be 'default' or 'alt', got %r" % (k, v))
        out[k] = v
    return out


_EXPECTED_CACHE = {}


def expected(task, flags):
    """Outputs of the reference solution ref(flags) on task['inputs']."""
    flags = _norm_flags(task, flags)
    source = task["ref"](flags)
    cache_key = (source, task["func"], json.dumps([list(a) for a in task["inputs"]]))
    if cache_key not in _EXPECTED_CACHE:
        load_error, results = _run(source, task["func"], task["inputs"], timeout=30)
        if load_error is not None:
            raise RuntimeError("reference of %s does not load: %s" % (task["id"], load_error))
        bad = [(i, r["err"]) for i, r in enumerate(results) if not r["ok"]]
        if bad:
            raise RuntimeError(
                "reference of %s fails on inputs %s (flags %s)" % (task["id"], bad, flags)
            )
        _EXPECTED_CACHE[cache_key] = [r["out"] for r in results]
    return json.loads(json.dumps(_EXPECTED_CACHE[cache_key]))


def switch_inputs(task, flags):
    """For each switch, the input indices on which that switch matters:
    flipping only that switch changes the expected output."""
    flags = _norm_flags(task, flags)
    base = expected(task, flags)
    out = {}
    for k in _keys(task):
        flipped = dict(flags)
        flipped[k] = "alt" if flags[k] == "default" else "default"
        other = expected(task, flipped)
        out[k] = [i for i in range(len(base)) if not same(base[i], other[i])]
    return out


def exclusive_inputs(matters):
    """From switch_inputs(): for each switch, the inputs on which that switch
    matters and no other switch does. A mistake on one switch cannot fail
    these inputs of another switch."""
    return {
        k: [i for i in idx if not any(i in other for j, other in matters.items() if j != k)]
        for k, idx in matters.items()
    }


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.S)


def extract_code(text, func=None):
    """Take the Python code out of a model reply.

    If the reply has ``` fences, return the last fenced block that defines
    func (or the last python block, or the last block). Without fences the
    text is returned as it is.
    """
    blocks = _FENCE.findall(text)
    if not blocks:
        # an opening fence that was never closed (reply cut short)
        m = re.search(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\r?\n", text)
        return text[m.end() :] if m else text
    if func:
        with_func = [b for _, b in blocks if re.search(r"def\s+%s\s*\(" % re.escape(func), b)]
        if with_func:
            return with_func[-1]
    py = [b for lang, b in blocks if lang.lower() in ("python", "py", "python3")]
    return (py or [b for _, b in blocks])[-1]


def grade(code_str, task, flags, timeout=6, *, isolated=False):
    """Grade submitted code against the hidden tests of (task, flags)."""
    if not isolated:
        raise RuntimeError("Run inside a disposable isolated environment and set isolated=True.")
    flags = _norm_flags(task, flags)
    exp = expected(task, flags)
    matters = switch_inputs(task, flags)
    only = exclusive_inputs(matters)
    n_total = len(exp)
    code = extract_code(code_str, task["func"])
    load_error, results = _run(code, task["func"], task["inputs"], timeout)

    error = None
    if load_error is not None:
        passed = [False] * n_total
        error = load_error
    else:
        passed = []
        for want, r in zip(exp, results):
            ok = bool(r["ok"]) and same(r["out"], want)
            passed.append(ok)
            if not r["ok"] and error is None:
                error = r["err"]
    return {
        "pass": all(passed),
        "n_pass": sum(passed),
        "n_total": n_total,
        "error": error,
        "by_switch": {k: all(passed[i] for i in idx) for k, idx in matters.items()},
        "by_switch_only": {k: all(passed[i] for i in idx) for k, idx in only.items()},
        "failed": [i for i, ok in enumerate(passed) if not ok],
    }


def check_references():
    """Exercise all authored reference functions. Never read submitted code."""
    from .tasks import TASKS, all_flag_settings

    settings = inputs = 0
    for task in TASKS:
        for flags in all_flag_settings(task):
            outputs = expected(task, flags)
            if len(outputs) != len(task["inputs"]):
                raise ValueError(f"Missing output for {task['id']}")
            settings += 1
            inputs += len(outputs)
    print(f"Checked {len(TASKS)} reference functions, {settings} settings, {inputs} outputs.")


if __name__ == "__main__":
    check_references()
