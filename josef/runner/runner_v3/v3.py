"""Adaptive concurrency only. Frozen V2 worker, routes, ledger and protocol."""
import os,sys,time,multiprocessing,shutil
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import design as d,ledger,runtime as rt,run as v1,v2,v2_routes as vr
S=d.S

def resources():
    vals={line.split(':')[0]:int(line.split()[1]) for line in open('/proc/meminfo') if line.startswith(('MemAvailable:','MemTotal:'))}
    return os.getloadavg()[0],vals['MemAvailable']/2**20,shutil.disk_usage(d.ROOT).free/2**30

def adjust(limit,load,ram,disk,cap=16):
    if ram<6 or disk<10:return 0
    if ram<12 or load>12:return max(4,limit-4)
    if ram>=20 and load<6:return min(cap,max(8,limit+2))
    return max(4,limit)

def schedule(pool,groups,stopped,metrics=resources,clock=time.monotonic,interval=90,cap=16):
    it=iter(groups); active=set(); finished=False; limit=8; last=clock(); paused_since=None
    while active or not finished:
        if stopped():finished=True
        if not finished and clock()-last>=interval:
            load,ram,disk=metrics(); new=adjust(limit,load,ram,disk,cap)
            if new!=limit:print('V3 LIMIT',limit,'->',new,'load',round(load,2),'available GiB',round(ram,1),flush=True)
            limit=new;last=clock()
            if limit==0:
                if paused_since is None:paused_since=last
                elif not active and last-paused_since>=180:raise RuntimeError("Resource pressure persists with no active workers; checkpoint and review")
            else:paused_since=None
        while not finished and not stopped() and len(active)+2<=limit:
            try:pair=next(it)
            except StopIteration:finished=True;break
            d.check(len(pair)==2,'expected paired issue blocks')
            for block in pair:active.add(pool.submit(v2.work,block))
        if not active:
            if finished or stopped():break
            # Resource pause rechecks every interval; prolonged idle raises above.
            time.sleep(5)
            continue
        done,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
        for t in done:
            active.remove(t);t.result()

def main():
    d.check(sys.argv[1:]==['PAID'],'Explicit PAID required')
    os.umask(0o077)
    with ledger.lock(S/'controller.lock'):
        d.verify();ledger.clean();vr.guard_project()
        d.check(not any((S/k).exists() for k in ('HOLD','STOP')),'review flags')
        target=d.read(S/'target.json')['issues'];d.check(target==37,'target drift')
        for k,p in [('target',S/'target.json'),('bundle',d.ROOT/'SHA256SUMS'),('v2-v2.py',d.ROOT/'v2.py'),('v2-v2_routes.py',d.ROOT/'v2_routes.py'),('v3-v3.py',d.ROOT/'v3.py')]:ledger.seal(k,d.sha(p))
        v1.audit(d.core()[:72],True);rt.host()
        d.check(os.cpu_count()>=8,'need eight CPUs')
        load,ram,disk=resources();d.check(ram>=16 and disk>=15,'insufficient resources at start')
        for f in ('DeepSeek','Gemma'):vr.get(f);vr.neutral(f);d.check(vr.token(f),'auth')
        rows=[r for r in d.core() if r[1]<=target]
        for r in rows:v2.archive_count(r);rt.guard(rt.dest(r))
        d.put(S/'v3_config.json',dict(target=target,initial_workers=8,max_workers=16,adaptive_interval_seconds=90,protocol='unchanged',files={n:d.sha(d.ROOT/n) for n in ('v3.py','v2.py','v2_routes.py')}))
        print('V3 START 8 workers; adaptive ceiling 16; unchanged ledger caps',flush=True)
        try:
            with ProcessPoolExecutor(max_workers=16,mp_context=multiprocessing.get_context('fork')) as pool:
                try:schedule(pool,v2.groups(rows),lambda:any((S/k).exists() for k in ('HOLD','STOP')))
                except BaseException:(S/'STOP').touch();raise
        finally:
            # Once workers have drained, preserve even a partial run. Do not unlock on failure.
            from snapshot import export
            try:v1.audit(d.core())
            finally:export(d.ROOT,False)
if __name__=='__main__':main()
