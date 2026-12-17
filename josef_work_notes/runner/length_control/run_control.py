#!/usr/bin/env python3
"""Length-matched control and replicate generations for V4 (paid inference; run on the original Docker host).

Copy this file into the original V4 kit directory (the folder that holds study.py, vertex.py, protocol.py and
parallel_v4.py, i.e. Dec17/) and run it there. It never edits the frozen V4 sources or results; new runs go to
runs/v5_control/<instance_id>/<arm>/. Arms:
  L0  - length-matched neutral instruction: same GLM prompt tokens as D3's rule (chosen by --calibrate), no topics; seed 4706.
  D0r - D0 again with decoding seed 4706 (replicate generation; V4 used 4705).
  D3r - D3 again with decoding seed 4706.
Everything else (model, endpoint, temperature, 50-turn cap, parser, Docker image, evaluator) is the V4 setup.

  python run_control.py --dry-run                         # offline: prompts, lengths, arm orders; no API, no Docker
  python run_control.py --calibrate --extra-budget 12     # 6 one-token calls: choose exact token-matched L0
  python run_control.py --extra-budget 12 --workers 2     # paid: ~150 runs, about $8-10 at V4 prices
"""
import argparse, json, random, sys, time, os, hashlib, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import protocol  # frozen V4 protocol

# Neutral candidates: D0's sentence plus restatements of the reply format the template already imposes. They add no
# topics, no reasoning steps and no style advice. The one whose GLM prompt-token count is closest to D3's is chosen by
# --calibrate (token counts only; no outcomes are seen), so L0 matches D3 in model tokens, not just characters.
L0_CANDIDATES = [
    'Write a free-form work note explaining the action. The note is ordinary text that comes before the command block '
    'described below. Nothing about its sections, labels, order, wording, length or layout is required; those choices '
    'are left to you.',
    'Write a free-form work note explaining the action. The note is ordinary text that comes before the command block '
    'described below. Nothing about its sections, labels, order, wording, length or layout is required; those choices '
    'are left to you. This adds no requirements beyond the reply format.',
    'Write a free-form work note explaining the action. The note is ordinary text that comes before the command block '
    'described below. Nothing about its sections, labels, order, wording, length or layout is required; those choices '
    'are left to you. This instruction adds no requirements beyond the reply format given here.',
    'Write a free-form work note explaining the action. The note is ordinary text that comes before the command block '
    'described below, and the command block itself stays exactly as specified. Nothing about its sections, labels, order, '
    'wording, length or layout is required; those choices are left to you. This adds no requirements beyond the reply format.',
]
CHOICE = Path(__file__).resolve().parent / 'runs/v5_control/l0_calibration.json'
L0_RULE = json.loads(CHOICE.read_text())['chosen_rule'] if CHOICE.exists() else L0_CANDIDATES[1]
CONTROL = {'L0': ('rule', L0_RULE, 4706), 'D0r': ('arm', 'D0', 4706), 'D3r': ('arm', 'D3', 4706)}
ORDER_SEED = 47052605
NEW = ROOT / "runs/v5_control"
HIST = ROOT / "runs/v4_vertex"
_original_rule = protocol.rule


def rule(arm):
    if arm.startswith('L0cand'): return L0_CANDIDATES[int(arm[6:])]
    if arm in CONTROL:
        kind, value, _ = CONTROL[arm]
        return value if kind == 'rule' else _original_rule(value)
    return _original_rule(arm)


protocol.rule = rule  # study.setup imports protocol.rule at call time


def orders(issues):
    rng = random.Random(ORDER_SEED)
    return {x['instance_id']: rng.sample(list(CONTROL), len(CONTROL)) for x in issues}


BANNED = ('evidence', 'hypothes', 'plan', 'check', 'next', 'heading', 'topic', 'verify', 'test', 'reason', 'step',
          'sentence', 'prose', 'concise', 'brief', 'detail', 'think')


def dry_run():
    d3 = _original_rule('D3')
    print('D3 rule :', len(d3), 'chars', len(d3.split()), 'words; logged GLM cost over D0 = 51 prompt tokens')
    for i, c in enumerate(L0_CANDIDATES):
        print(f'L0 candidate {i}:', len(c), 'chars', len(c.split()), 'words')
        for w in BANNED: assert w not in c.lower(), f'candidate {i} mentions {w!r}'
    print('L0 in use:', 'calibrated' if CHOICE.exists() else 'NOT YET CALIBRATED (run --calibrate)')
    for arm in CONTROL: print(f'{arm}: seed {CONTROL[arm][2]} | {rule(arm)}')
    m = json.loads((ROOT / 'manifest.json').read_text()); issues = m['issues'][1:]
    o = orders(issues); print(len(issues), 'issues; first orders:', list(o.items())[:3])
    print('DRY RUN OK: no API calls, no Docker.')


def historical_preflight():
    import parallel_v4, vertex
    # Verify original archived protocol against its original project ID, without
    # changing the live API URL, the actual destination project, or archived files.
    archived = json.loads((HIST / 'protocol.json').read_text())
    actual = vertex.PROJECT
    try:
        vertex.PROJECT = archived['project']
        return parallel_v4.preflight()
    finally:
        vertex.PROJECT = actual


def configure_live():
    import parallel_v4, vertex
    if not os.environ.get('GOOGLE_CLOUD_PROJECT'):
        raise RuntimeError('Set GOOGLE_CLOUD_PROJECT explicitly to an authorized project')
    if vertex.PROJECT != os.environ['GOOGLE_CLOUD_PROJECT']:
        raise RuntimeError('Unexpected live project')
    NEW.mkdir(parents=True, exist_ok=True)
    vertex.RUN = NEW
    vertex.LEDGER = NEW / 'spend.jsonl'
    parallel_v4.RUN = NEW
    parallel_v4.STOP = NEW / 'parallel-stop.json'
    parallel_v4.RESERVATIONS = NEW / 'parallel-reservations'
    parallel_v4.RESERVATIONS.mkdir(exist_ok=True)


def calibrate(limit):
    import study, vertex, parallel_v4, requests
    if CHOICE.exists():
        raise RuntimeError('Calibration already exists; use the frozen choice')
    vertex.install(study)
    counts = {}
    for arm in ['D0', 'D3'] + [f'L0cand{i}' for i in range(len(L0_CANDIDATES))]:
        body = {'model': vertex.MODEL, 'messages': [{'role': 'system', 'content': study.setup(arm)[0]['system_template']}, {'role': 'user', 'content': 'Hello'}],
                'temperature': 0, 'max_tokens': 1, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}}
        vertex.CURRENT = 'v5_calibration/' + arm
        auth = vertex.token()
        reservation = parallel_v4.reserve(limit)
        try:
            r = requests.post(vertex.BASE + '/chat/completions', json=body, timeout=120,
                              headers={'Authorization': 'Bearer ' + auth, 'Content-Type': 'application/json'})
            r.raise_for_status()
            data = r.json(); u = data['usage']
            parallel_v4.settle(reservation, dict(time=time.time(), trajectory=vertex.CURRENT,
                request_id=data.get('id'), usage=u, estimated_usd=vertex.cost(u),
                weight_version=(data.get('metadata') or {}).get('weight_version')), limit)
            counts[arm] = u['prompt_tokens']
            print(arm, counts[arm], flush=True)
        except Exception as exc:
            parallel_v4.stop(f'Calibration failure: {type(exc).__name__}; reconcile billing before resuming')
            raise
    best = min(range(len(L0_CANDIDATES)), key=lambda i: (abs(counts[f'L0cand{i}'] - counts['D3']), i))
    gap = counts[f'L0cand{best}'] - counts['D3']
    record = dict(prompt_tokens=counts, chosen=best, chosen_rule=L0_CANDIDATES[best], token_gap_vs_D3=gap,
                  historical_gap=counts['D3']-counts['D0'], project=vertex.PROJECT)
    parallel_v4.put(NEW/'calibration_attempt.json', record)
    if counts['D3'] - counts['D0'] != 51 or gap != 0:
        raise RuntimeError(f'Calibration does not match frozen requirements: D3-D0={counts["D3"]-counts["D0"]}, L0-D3={gap}. Review before any study runs.')
    parallel_v4.put(CHOICE, record)
    print('Exact token match:', record, flush=True)


def init_worker(limit):
    import study, parallel_v4, vertex
    configure_live()
    parallel_v4.init_worker(limit)            # Vertex adapter, budget ledger, serial evaluator (unchanged code)
    study.RUN = ROOT / 'runs/v5_control'
    patched = study.setup
    def setup(arm):
        ac, mc, ec = patched(arm)
        if arm in CONTROL: mc['model_kwargs']['seed'] = CONTROL[arm][2]
        return ac, mc, ec
    study.setup = setup


def work(job):
    """Mirrors parallel_v4.work (disk guard, stop file, pending-evaluation handling), with control arms and paths."""
    import shutil, study, vertex, parallel_v4
    issue, arms = job; iid = issue['instance_id']; pending_errors = 0; image = None
    try:
        if parallel_v4.STOP.exists(): return iid, 'stopped'
        if shutil.disk_usage(ROOT).free < 25 * 1024 ** 3:
            parallel_v4.stop('Less than 25 GiB free on root filesystem; review Docker storage.'); return iid, 'disk stop'
        for arm in arms:
            if parallel_v4.STOP.exists(): return iid, 'stopped'
            vertex.CURRENT = f'v5_control/{iid}/{arm}'
            dest = study.RUN / iid / arm
            if (dest / 'result.json').exists(): continue
            if (dest / 'started.json').exists() and not (dest / 'generation.json').exists():
                print('Interrupted generation preserved (not rerun):', dest, flush=True); continue
            if not (dest / 'generation.json').exists():
                with parallel_v4.locked(parallel_v4.RUN / '.parallel-eval.lock'):
                    image = study.task_image(issue)
                    archived_image = json.loads((HIST / (iid + ".image.json")).read_text())["digest"]
                    if image != archived_image:
                        raise RuntimeError(f"Image digest differs from historical V4: {iid}")
            try:
                r = study.play(issue, arm, image)
            except parallel_v4.PendingEvaluation as exc:
                pending_errors += 1; print('Pending evaluation:', dest, exc, flush=True)
                if pending_errors >= 3:
                    parallel_v4.stop('Three pending evaluations within ' + iid); return iid, 'evaluation stop'
                continue
            print(vertex.CURRENT, r.get('success'), r.get('exit'), r.get('steps'), flush=True)
        return iid, 'inspected'
    except Exception as exc:
        if not parallel_v4.STOP.exists(): parallel_v4.stop(f'{iid}: {type(exc).__name__}: {exc}')
        print('Worker stopped:', iid, repr(exc), flush=True)
        return iid, 'error'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--extra-budget', type=float, help='total new estimated spend, including calibration, persisted across resumes')
    ap.add_argument('--workers', type=int, default=2, choices=(1, 2, 3, 4))
    ap.add_argument('--issues', type=int, default=50, choices=range(1,51))
    a = ap.parse_args()
    if a.dry_run: return dry_run()
    import concurrent.futures, multiprocessing, parallel_v4, vertex
    if not os.environ.get('GOOGLE_CLOUD_PROJECT'):
        ap.error('Set GOOGLE_CLOUD_PROJECT explicitly')
    issues = historical_preflight()[:a.issues]
    subprocess.run(['docker','info'], check=True, stdout=subprocess.DEVNULL)
    if shutil.disk_usage(ROOT).free < 25*1024**3:
        raise RuntimeError('Less than 25 GiB free on root filesystem')
    if a.check_only:
        print('Offline preflight passed; live endpoint not queried:', vertex.BASE)
        return
    if not a.extra_budget or not 0 < a.extra_budget <= 12:
        ap.error('--extra-budget in (0, 12] is required for paid operations')
    configure_live()
    with parallel_v4.locked(NEW/'.controller.lock', nonblocking=True):
        config_path = NEW/'control_budget.json'
        config = dict(project=vertex.PROJECT, model=vertex.MODEL, budget=a.extra_budget, issues=a.issues,
                      seed=4706, order_seed=ORDER_SEED, runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise RuntimeError('Frozen budget or protocol changed; do not reset the cap on resume')
        else:
            if vertex.LEDGER.exists() or CHOICE.exists():
                raise RuntimeError('Existing spend/calibration without frozen budget; manual audit needed')
            parallel_v4.put(config_path, config)
        if parallel_v4.STOP.exists() or any(parallel_v4.RESERVATIONS.glob('*.json')):
            raise RuntimeError('Outstanding stop/reservation; reconcile billing before resuming')
        limit = config['budget']
        if a.calibrate: return calibrate(limit)
        if not CHOICE.exists(): ap.error('Run --calibrate with the same budget and issue count first')
        choice = json.loads(CHOICE.read_text())
        if choice['project'] != vertex.PROJECT or choice['token_gap_vs_D3'] != 0 or choice['historical_gap'] != 51:
            raise RuntimeError('Calibration mismatch')
        if rule('L0') != choice['chosen_rule']:
            raise RuntimeError('Restart after calibration to load frozen L0 rule')
        frozen = dict(arms={k:dict(rule=rule(k),seed=v[2]) for k,v in CONTROL.items()},
                      order_seed=ORDER_SEED, project=vertex.PROJECT, limit=limit, issues=a.issues)
        fp = NEW/'control_protocol.json'
        if fp.exists() and json.loads(fp.read_text()) != frozen:
            raise RuntimeError('Control protocol changed')
        if not fp.exists(): parallel_v4.put(fp, frozen)
        o = orders(issues); vertex.token()
        print(f'Control runs: {len(issues)} x {len(CONTROL)}; total estimated new cap ${limit:.2f}; already spent ${vertex.total():.4f}', flush=True)
        with concurrent.futures.ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context('spawn'),
                    initializer=init_worker, initargs=(limit,)) as pool:
            for r in pool.map(work, [(x,o[x['instance_id']]) for x in issues]): print('Issue:',r,flush=True)
        completed = sum((NEW/x['instance_id']/arm/'result.json').exists() for x in issues for arm in CONTROL)
        print(f'Completed {completed}/{len(issues)*len(CONTROL)}; estimated new spend ${vertex.total():.4f}',flush=True)
        if completed != len(issues)*len(CONTROL) or parallel_v4.STOP.exists():
            raise SystemExit('Incomplete run; review stop file, missing cells and spend. Do not reset cap.')


if __name__ == '__main__':
    main()
