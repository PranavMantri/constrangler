"""One controller per study directory. Never copy the state to start a second controller."""
from design import *
import runtime as rt,ledger,routes,sys,time,sqlite3,collections,itertools,multiprocessing,subprocess
from concurrent.futures import ProcessPoolExecutor
def plan(s):
    if s=='core':return core()
    if s=='panel':return panel()
    check(s=='fresh','study')
    x=read(S/'fresh.json')
    check(x['gold']==sha(S/'fresh_gold.json'),'gold drift')
    ledger.seal('fresh',sha(S/'fresh.json'))
    return x['schedule']
def audit(rows,strict=False):
    sums=collections.defaultdict(collections.Counter)
    data=[]
    for row in rows:
        s,j,f,i,a,seed=row
        d=rt.dest(row)
        t=sums[f,a]
        t['planned']+=1
        if (d/'result.json').exists():
            r=rt.validate(d,row)
            turns=read(d/'turns.json')
            check(sum(x['input_tokens'] for x in turns)==r['input_tokens'] and sum(x['output_tokens'] for x in turns)==r['output_tokens'],'token sums')
            with ledger.tx() as db:
                bills=db.execute('select charge,info from calls where cell=?',(str(d.relative_to(S)),)).fetchall()
            check(len(bills)==len(turns) and all(c is not None for c,l in bills),'receipt count')
            check(abs(sum(c for c,l in bills)/1e9-r['recorded_cost_usd'])<1e-6,'cost mismatch')
            check(all((json.loads(l)['usage']['prompt_tokens'],json.loads(l)['usage']['completion_tokens'])==(u['input_tokens'],u['output_tokens']) for (c,l),u in zip(bills,turns)),'usage mismatch')
            if a in ['L0','D3r']:check(turns[0]['input_tokens']==read(d.parent/'equal_input.json'),'first-call gap')
            t.update(done=1,official=int(r['official']),resolved=r['success'],cost=r['recorded_cost_usd'],seconds=r['seconds'])
            data.append(dict(study=s,family=f,seed=seed,first_input=turns[0]['input_tokens'],**r))
        else:
            state='evaluation_pending' if (d/'generation.json').exists() else 'interrupted' if (d/'started.json').exists() else 'missing'
            t[state]+=1
            check(not strict,str(row)+' '+state)
    if strict:return
    for key,t in sums.items():
        print(*key,dict(t),'success bounds',t['resolved'],t['resolved']+t['planned']-t['done'])
    if data:
        with (S/(rows[0][0]+'_observed.csv')).open('w') as file:
            w=csv.DictWriter(file,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for f in sorted({r[2] for r in rows}):
        sub=[t for (g,a),t in sums.items() if g==f]
        n=sum(t['done'] for t in sub)
        if n:print(f,'inference USD, mean/cell, 2x remaining forecast',sum(t['cost'] for t in sub),sum(t['cost'] for t in sub)/n,2*sum(t['cost'] for t in sub)/n*sum(t['planned']-t['done'] for t in sub))
def execute(s,n,workers,evaluation=False):
    rows=plan(s)
    check(1<=workers<=2,'workers')
    if s=='core':
        check(3<=n<=50,'range')
        rows=[r for r in rows if r[1]<=n]
    if not evaluation:
        check(not any((S/k).exists() for k in ['HOLD','STOP']),'review status first')
        rt.host()
        if s!='core' or n>3:
            audit(core()[:72],True)
            if s!='core':audit(core(),True)
            freeze(S/'target.json',dict(issues=n if s=='core' else 50))
            ledger.seal('target',sha(S/'target.json'))
        if s=='panel':
            audit(plan('fresh'),True)
            check(read(S/'vertex.json')['GLM']['tag']==read(ROOT/'history/control_protocol.json')['project'],'anchor mismatch')
            glm={(r['issue'],r['arm']) for r in csv.DictReader((ROOT/'history/glm.csv').open())}
            check(all((r[3],a) in glm for r in rows for a in ['D0r','D3r']),'missing GLM anchors')
        for f in sorted({r[2] for r in rows}):
            routes.get(f,True)
            routes.neutral(f)
            check(routes.token(f),'auth')
        if s=='fresh':
            for q in read(S/'fresh.json')['issues']:rt.image(q['instance_id'],True)
        for r in rows:rt.guard(rt.dest(r))
    # fork retains the controller lock if the parent unexpectedly dies.
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for j,group in itertools.groupby(rows,key=lambda r:r[1]):
            if not evaluation and (S/'STOP').exists():break
            jobs=[pool.submit(rt.block,list(block),evaluation) for f,block in itertools.groupby(group,key=lambda r:r[2])]
            for task in jobs:task.result()
            if not evaluation and (S/'HOLD').exists():break
def main(cmd='dry',*args):
    os.umask(0o077)
    if cmd=='dry':return verify()
    S.mkdir(exist_ok=True)
    if cmd=='stop':return (S/'STOP').touch()
    if cmd=='status':
        if not (S/'calls.sqlite').exists():print('No ledger here. Check original study location before use.');return
        with ledger.tx() as db:print('USD incl holds',{k:v/1e9 for k,v in ledger.status(db).items()},'pending',ledger.pending(db))
        print('flags',[x for x in ['HOLD','STOP'] if (S/x).exists()],'completed',sum(1 for _ in S.glob('runs/*/*/*/*/result.json')))
        return
    with ledger.lock(S/'controller.lock'):
        if cmd=='select':ledger.clean()
        if cmd=='export':
            from snapshot import export
            return export(ROOT,False)
        verify()
        if cmd=='host':return rt.host()
        if cmd=='prices':
            for f in ('DeepSeek','Gemma'):print(f,json.dumps(routes.options(f),indent=2))
            return
        if cmd=='billing':
            print('OpenRouter key-wide usage and remaining limit, USD')
            d=routes.request(routes.API+'/key',routes.token('DeepSeek'))['data']
            return print({k:d.get(k) for k in ['usage','limit_remaining','limit']})
        if cmd=='reconcile':
            i,usd,note=args
            check(len(note)>10,'supply receipt reference')
            return ledger.settle(int(i),float(usd),'manual '+note,True)
        if cmd=='audit':return audit(plan(*args))
        if cmd=='evaluate':return execute(args[0],50,1,True)
        ledger.clean()
        if cmd=='unlock':
            check(len(args)==1 and len(args[0])>10,'review reason')
            put(S/'reviews'/(str(time.time_ns())+'.json'),args[0])
            for name in ['STOP','HOLD']:(S/name).unlink(missing_ok=True)
            return
        if cmd=='archive-interrupted':
            rel,reason=args
            d=(S/rel).resolve()
            check(d in [rt.dest(r) for s in ['core','panel']+(['fresh'] if (S/'fresh.json').exists() else []) for r in plan(s)] and (d/'started.json').exists() and not (d/'generation.json').exists() and not (d/'result.json').exists() and len(reason)>10,'only reviewed interruptions')
            p=S/'interrupted'/str(time.time_ns())
            put(p/'reason.json',dict(cell=rel,reason=reason))
            d.rename(p/'attempt')
            with ledger.tx() as db:db.execute('update calls set cell=? where cell=?',(str(p.relative_to(S)),rel))
            return
        ledger.seal('bundle',sha(ROOT/'SHA256SUMS'))
        if cmd=='select':return routes.select(args)
        if cmd=='prepare-fresh':
            prepare(int(args[0]),list(args[1:]))
            return print('locked',len(plan('fresh')))
        if cmd=='images':
            for q in read(S/'fresh.json')['issues']:rt.image(q['instance_id'],True,True)
            return
        if cmd=='vertex':
            check(args[-1]=='AUTHORIZE-GLM','explicit authorization needed')
            return routes.enable_vertex(*map(float,args[:3]),int(args[3]))
        check(args and args[-1]=='PAID' and cmd in ('calibrate','pilot','expand','fresh','panel'),'unknown command or missing PAID')
        check(not any((S/x).exists() for x in ('HOLD','STOP')),'audit first')
        if cmd=='calibrate':
            rt.host()
            for f in ['DeepSeek','Gemma']:routes.get(f,True)
            for f in ['DeepSeek','Gemma']:routes.calibrate(f)
        elif cmd=='pilot':execute('core',3,int(args[0]))
        elif cmd=='expand':execute('core',int(args[0]),int(args[1]))
        else:execute(cmd,50,int(args[0]))
if __name__=='__main__':main(*sys.argv[1:])
