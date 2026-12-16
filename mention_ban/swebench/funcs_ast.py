"""Functions a diff edits, resolved with ast on the original file (fetched from the SWE-bench image)."""
import ast, re, subprocess, json, functools
from pathlib import Path
CACHE = Path('src_cache'); CACHE.mkdir(exist_ok=True)
def image(iid): return 'docker.io/swebench/sweb.eval.x86_64.' + iid.replace('__', '_1776_').lower() + ':latest'
def source(iid, path):
    f = CACHE / (iid + '__' + path.replace('/', '__'))
    if not f.exists():
        r = subprocess.run(['docker', 'run', '--rm', image(iid), 'git', '-C', '/testbed', 'show', f'HEAD:{path}'], capture_output=True, text=True)
        f.write_text(r.stdout if r.returncode == 0 else '')
    return f.read_text()
def spans(src):
    try: tree = ast.parse(src)
    except SyntaxError: return []
    return [(n.lineno, n.end_lineno, n.name) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')
DEF = re.compile(r'^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(')
def edited_functions(iid, patch):
    out = []; f = None; old = 0; sp = []
    for line in (patch or '').splitlines():
        if line.startswith('diff --git'):
            f = line.split(' b/')[-1]; sp = spans(source(iid, f)) if f.endswith('.py') and 'test' not in f.lower() else None; continue
        if line.startswith(('---', '+++')) or sp is None: continue
        m = HUNK.match(line)
        if m: old = int(m.group(1)); continue
        if not line: continue
        tag, body = line[0], line[1:]
        if tag == ' ': old += 1; continue
        if tag in '+-' and body.strip() and not body.strip().startswith('#'):
            ln = old if tag == '-' else max(old - 1, 1)   # '+' inserted after old-1
            d = DEF.match(body)
            if d and tag == '+': name = d.group(1)
            else:
                inner = [s for s in sp if s[0] <= ln <= s[1] or (tag == '+' and s[0] <= old <= s[1] and s[0] < old)]
                name = min(inner, key=lambda s: s[1] - s[0])[2] if inner else None
            if name and name not in out: out.append(name)
        if tag == '-': old += 1
    return out
