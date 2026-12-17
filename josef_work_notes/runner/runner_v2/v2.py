"""Same frozen experiment, two concurrent issue pairs; no changes to V1 files."""
import sys, itertools, multiprocessing, time, os, shutil, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import design as d, ledger, runtime as rt, run as v1, v2_routes as vr
S=d.S

def archive(row):
    p=rt.dest(row); rel=str(p.relative_to(S)); marker=d.read(p/'v2_reasoning.json')
    d.check((p/'started.json').exists() and not any((p/k).exists() for k in ('generation.json','result.json')), 'unexpected anomaly state; manual review')
    dest=S/'interrupted'/str(time.time_ns())
    with ledger.tx() as db:
        bills=db.execute('select id,charge from calls where cell=?',(rel,)).fetchall()
        d.check(bills and all(c is not None for _,c in bills) and marker['receipt'] in [i for i,_ in bills], 'unsettled anomaly')
        d.put(dest/'reason.json',dict(cell=rel,reason='Provider returned reasoning despite disabled thinking; V2 bounded retry',v2_reasoning=True,marker=marker))
        p.rename(dest/'attempt')
        db.execute('update calls set cell=? where cell=?',(str(dest.relative_to(S)),rel))
    d.put(dest/'archive_complete.json',True)
    print('V2 ARCHIVED',row,flush=True)

def archive_count(row):
    rel=str(rt.dest(row).relative_to(S)); n=0
    for f in (S/'interrupted').glob('*/reason.json'):
        a=d.read(f)
        if a.get('v2_reasoning') and a['cell']==rel:
            d.check((f.parent/'archive_complete.json').exists(),'Incomplete V2 archive; review before resuming')
            n+=1
    return n

def work(rows):
    import study,protocol
    original=(study.setup,protocol.rule,study.LitellmTextbasedModel,study.evaluate)
    oldlock=ledger.lock; oldroutes=rt.routes
    _,_,family,i,_,_=rows[0]
    q=next(x for x in d.M['issues'] if x['instance_id']==i)
    # SWE-bench evaluator container names can collide within an issue; keep that lock.
    def issue_lock(path,wait=False):
        if path==S/'evaluation.lock':path=S/('evaluation-'+i+'.lock')
        return oldlock(path,wait)
    ledger.lock=issue_lock; rt.routes=vr
    try:
        route=vr.get(family)
        for row in rows:
            p=rt.dest(row)
            if (p/'result.json').exists():rt.validate(p,row);continue
            if any((S/k).exists() for k in ('STOP','HOLD')):return
            while archive_count(row)<2:
                if any((S/k).exists() for k in ('STOP','HOLD')):return
                rt.guard(p)
                d.check(shutil.disk_usage(d.ROOT).free>8*2**30,'disk low')
                image=rt.image(i)
                rt.install(study,protocol,*original,row,route,image)
                d.freeze(p/'batch.json',dict(row=row,image=image,route=route,rule=protocol.rule(row[4]),revision=d.M['revision']))
                if not (p/'begin.json').exists():d.put(p/'begin.json',time.time())
                try:
                    study.play(q,row[4],image)
                    d.check(not (p/'v2_reasoning.json').exists(),'reasoning marker on apparently complete cell')
                    rt.validate(p,row)
                    d.put(p/'end.json',time.time())
                    print('completed',row,flush=True)
                    break
                except Exception:
                    # Only known, fully settled reasoning anomalies are recoverable.
                    if (p/'v2_reasoning.json').exists() and not (S/'HOLD').exists():
                        archive(row)
                    else:raise
                finally:study.setup,protocol.rule,study.LitellmTextbasedModel,study.evaluate=original
            else:print('V2 QUARANTINED',row,flush=True)
    except BaseException:
        (S/'STOP').touch();raise
    finally:
        study.setup,protocol.rule,study.LitellmTextbasedModel,study.evaluate=original
        ledger.lock=oldlock;rt.routes=oldroutes

def groups(rows):
    for _, issue in itertools.groupby(rows,key=lambda r:r[1]):
        blocks=[list(b) for _,b in itertools.groupby(issue,key=lambda r:r[2])]
        if any(not (rt.dest(r)/'result.json').exists() and archive_count(r)<2 for b in blocks for r in b):yield blocks

def main():
    d.check(sys.argv[1:]==['PAID'],'Explicit PAID required')
    os.umask(0o077)
    with ledger.lock(S/'controller.lock'):
        d.verify();ledger.clean();vr.guard_project()
        d.check(not (S/'HOLD').exists() and not (S/'STOP').exists(),'review STOP/HOLD before V2')
        target=d.read(S/'target.json')['issues'];d.check(target==37,'unexpected target')
        ledger.seal('target',d.sha(S/'target.json'));ledger.seal('bundle',d.sha(d.ROOT/'SHA256SUMS'))
        v1.audit(d.core()[:72],True);rt.host()
        d.check(os.cpu_count()>=8,'need eight CPUs')
        for f in ('DeepSeek','Gemma'):vr.get(f);vr.neutral(f);d.check(vr.token(f),'auth')
        rows=[r for r in d.core() if r[1]<=target]
        for r in rows:archive_count(r);rt.guard(rt.dest(r))
        for name in ('v2.py','v2_routes.py'):ledger.seal('v2-'+name,d.sha(d.ROOT/name))
        d.put(S/'v2_config.json',dict(target=target,workers=4,issues_at_once=2,max_reasoning_attempts=2,protocol='unchanged',files={n:d.sha(d.ROOT/n) for n in ('v2.py','v2_routes.py')}))
        it=iter(groups(rows))
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
            while not any((S/k).exists() for k in ('STOP','HOLD')):
                wave=list(itertools.islice(it,2))
                if not wave:break
                tasks=[pool.submit(work,b) for pair in wave for b in pair]
                for t in tasks:t.result()
        v1.audit(d.core())
        from snapshot import export
        export(d.ROOT,False)
if __name__=='__main__':main()
