"""Find names of functions whose bodies a unified diff edits (heuristic, no checkout needed)."""
import re
DEF = re.compile(r'^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(')
HDR = re.compile(r'^@@ [^@]* @@\s?(.*)$')

def edited_functions(patch: str):
    """Return ordered list of (file, func) whose bodies the diff changes. Skips test files."""
    out, f, ctx_def = [], None, None
    for line in patch.splitlines():
        if line.startswith('diff --git'):
            f = line.split(' b/')[-1]; ctx_def = None; continue
        if line.startswith(('---', '+++')): continue
        m = HDR.match(line)
        if m:
            d = DEF.match(m.group(1)); ctx_def = (d.group(1), len(m.group(1))-len(m.group(1).lstrip())) if d else None; continue
        if not line or f is None: continue
        tag, body = line[0], line[1:]
        d = DEF.match(body)
        ind = len(body) - len(body.lstrip())
        if body.strip() and ctx_def and not d and ind <= ctx_def[1]:
            ctx_def = None                 # dedented out of the function
        if d:
            ctx_def = (d.group(1), ind)
        if tag in '+-' and body.strip() and not body.strip().startswith('#'):
            name = ctx_def[0] if ctx_def else None
            if name and (f, name) not in out and 'test' not in f.lower():
                out.append((f, name))
    return out
