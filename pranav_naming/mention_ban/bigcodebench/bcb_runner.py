"""BigCodeBench test runner, executed INSIDE the e2json-bcb-sandbox container (python 3.10) by bcb_score.py.
Follows the official harness (bigcodebench/eval/__init__.py: unsafe_execute + eval/utils.py), condensed:
fresh process per program, fresh temp working dir, TZ=UTC, OMP_NUM_THREADS=1, rlimits (AS/DATA 30 GB, stack 10 MB),
stdout/stderr/stdin swallowed, kill/system/subprocess guarded, code + test exec'd as module "__test__",
unittest.TestLoader().loadTestsFromTestCase(TestCases); pass iff no failures and no errors (and no timeout).

  python bcb_runner.py /w/tasks /out/results.json   (driver: runs every <name>.json {"code","test"} in parallel)
  python bcb_runner.py --one <task.json> <result.json>
env: WORKERS (default 8), TIMEOUT (per program, seconds, default 240 = official TIMEOUT_LIMIT)
"""
import contextlib, io, json, os, signal, subprocess, sys, tempfile, time

MAX_AS = 30 * 1024 * 1024 * 1024
MAX_DATA = 30 * 1024 * 1024 * 1024
MAX_STACK = 10 * 1024 * 1024


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):
    def read(self, *a, **k): raise IOError
    def readline(self, *a, **k): raise IOError
    def readlines(self, *a, **k): raise IOError
    def readable(self, *a, **k): return False


class redirect_stdin(contextlib._RedirectStream):
    _stream = "stdin"


@contextlib.contextmanager
def swallow_io():
    s = WriteOnlyStringIO()
    op, orun = subprocess.Popen, subprocess.run

    def _popen(*a, **k):
        if not k.get("capture_output"):
            k.setdefault("stdout", subprocess.PIPE); k.setdefault("stderr", subprocess.PIPE)
        else:
            k.pop("stdout", None); k.pop("stderr", None)
        return op(*a, **k)

    def _run(*a, **k):
        if not k.get("capture_output"):
            k.setdefault("stdout", subprocess.PIPE); k.setdefault("stderr", subprocess.PIPE)
        else:
            k.pop("stdout", None); k.pop("stderr", None)
        return orun(*a, **k)

    with contextlib.redirect_stdout(s), contextlib.redirect_stderr(s), redirect_stdin(s):
        subprocess.Popen, subprocess.run = _popen, _run
        try:
            yield
        finally:
            subprocess.Popen, subprocess.run = op, orun


@contextlib.contextmanager
def time_limit(seconds):
    def h(signum, frame): raise TimeoutException("Timed out!")
    signal.setitimer(signal.ITIMER_REAL, seconds); signal.signal(signal.SIGALRM, h)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


@contextlib.contextmanager
def safe_environment():
    """Official safe_environment: block kill/killall of foreign processes; Popen children get their own session."""
    ok, okpg, osys, ocall, ocheck, orun, opopen, oospopen = (os.kill, os.killpg, os.system, subprocess.call,
                                                             subprocess.check_output, subprocess.run, subprocess.Popen, os.popen)
    me = os.getpid(); mypg = os.getpgid(me); kids = []

    def safe_kill(pid, sig):
        try:
            os.getpgid(pid)
            if pid == me or pid in kids: ok(pid, sig)
        except ProcessLookupError:
            pass

    def safe_killpg(pgid, sig):
        if pgid == mypg or pgid in {os.getpgid(p) for p in kids}: okpg(pgid, sig)

    def safe_system(cmd):
        return 0 if ("kill" in cmd or "killall" in cmd) else osys(cmd)

    def safe_call(cmd, *a, **k):
        return 0 if ("kill" in cmd or "killall" in cmd) else ocall(cmd, *a, **k)

    def safe_check(cmd, *a, **k):
        return b"" if "ps" in cmd else ocheck(cmd, *a, **k)

    def safe_run(*a, **k):
        if "kill" in a[0] or "killall" in a[0]: return subprocess.CompletedProcess(a, 0, b"", b"")
        return orun(*a, **k)

    class SafePopen(opopen):
        def __init__(self, *a, **k):
            k["preexec_fn"] = os.setsid; super().__init__(*a, **k); kids.append(self.pid)

        def communicate(self, *a, **k):
            try:
                return super().communicate(*a, **k)
            except subprocess.TimeoutExpired:
                return None, None

        def kill(self): safe_kill(self.pid, signal.SIGTERM)
        def terminate(self): safe_kill(self.pid, signal.SIGTERM)

    def safe_ospopen(cmd):
        return oospopen("echo Intercepted") if ("kill" in cmd or "killall" in cmd) else oospopen(cmd)

    def safe_exec(*a, **k): pass

    oexec = (os.execv, os.execvp, os.execvpe)
    os.kill, os.killpg, os.system = safe_kill, safe_killpg, safe_system
    subprocess.call, subprocess.check_output, subprocess.run, subprocess.Popen = safe_call, safe_check, safe_run, SafePopen
    os.popen = safe_ospopen; os.execv = os.execvp = os.execvpe = safe_exec
    try:
        yield
    finally:
        for p in kids:
            try:
                ok(p, signal.SIGKILL)
            except Exception:
                pass
        os.kill, os.killpg, os.system = ok, okpg, osys
        subprocess.call, subprocess.check_output, subprocess.run, subprocess.Popen = ocall, ocheck, orun, opopen
        os.popen = oospopen; os.execv, os.execvp, os.execvpe = oexec


def reliability_guard():
    import resource, faulthandler, builtins
    os.environ["TZ"] = "UTC"; time.tzset()
    os.environ["OMP_NUM_THREADS"] = "1"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"; os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    resource.setrlimit(resource.RLIMIT_AS, (MAX_AS, MAX_AS))
    resource.setrlimit(resource.RLIMIT_DATA, (MAX_DATA, MAX_DATA))
    resource.setrlimit(resource.RLIMIT_STACK, (MAX_STACK, MAX_STACK))
    faulthandler.disable()
    builtins.exit = None; builtins.quit = None
    import matplotlib.pyplot as plt
    plt.close("all")


def run_one(task_path, res_path, timeout):
    import types, unittest, builtins, shutil
    task = json.load(open(task_path))
    res = {"status": "fail", "details": {}}
    t0 = time.time()
    with safe_environment(), tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        rmtree, rmdir, chdir = shutil.rmtree, os.rmdir, os.chdir
        reliability_guard()
        mod = types.ModuleType("__test__")
        mod.__dict__.update({"__builtins__": builtins, "__file__": "__test__.py", "__package__": None, "__doc__": None,
                             "sys": sys, "os": os, "environ": os.environ})
        try:
            with swallow_io():
                exec(compile(task["code"] + "\n" + task["test"], "__test__.py", "exec"), mod.__dict__)
                sys.modules["__test__"] = mod
                suite = unittest.TestLoader().loadTestsFromTestCase(getattr(mod, "TestCases"))
                tr = unittest.TestResult()
                with time_limit(timeout):
                    suite.run(tr)
            for t, tb in tr.failures + tr.errors:
                res["details"][t.id().split(".")[-1]] = tb[-1500:]
            res["status"] = "pass" if not res["details"] and tr.testsRun > 0 else "fail"
            res["tests_run"] = tr.testsRun
        except BaseException as e:
            res["details"]["ALL"] = repr(e)[-1500:]
        shutil.rmtree, os.rmdir, os.chdir = rmtree, rmdir, chdir
        os.chdir("/")
    res["wall_s"] = round(time.time() - t0, 2)
    with open(res_path, "w") as f:
        json.dump(res, f)
    os._exit(0)


def driver(task_dir, out_path):
    from concurrent.futures import ThreadPoolExecutor
    workers = int(os.environ.get("WORKERS", 8)); timeout = float(os.environ.get("TIMEOUT", 240))
    names = sorted(f[:-5] for f in os.listdir(task_dir) if f.endswith(".json"))
    rdir = tempfile.mkdtemp(prefix="bcbres_")
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")

    def go(n):
        rp = os.path.join(rdir, n + ".json"); t0 = time.time()
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one", os.path.join(task_dir, n + ".json"), rp],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                             cwd="/tmp", env=dict(env, TIMEOUT=str(timeout)), start_new_session=True)
        try:
            p.wait(timeout + 30)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(p.pid, signal.SIGKILL)  # also reaps stray children of the program
        except ProcessLookupError:
            pass
        p.wait()
        try:
            r = json.load(open(rp))
        except Exception:
            r = {"status": "timeout" if time.time() - t0 >= timeout else "crash", "details": {}, "returncode": p.returncode}
        r["ok"] = r["status"] == "pass"; r["wall_s"] = round(time.time() - t0, 2)
        return n, r

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(go, names))
    with open(out_path, "w") as f:
        json.dump(res, f)
    print(json.dumps({"n": len(res), "pass": sum(r["ok"] for r in res.values())}))


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        run_one(sys.argv[2], sys.argv[3], float(os.environ.get("TIMEOUT", 240)))
    else:
        driver(sys.argv[1], sys.argv[2])
