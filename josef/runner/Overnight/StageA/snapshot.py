"""Private allowlist export. Abort on common credential patterns or file changes."""
import os,sys,time,re,tarfile,hashlib,fcntl
from pathlib import Path
def export(root,glm):
    os.umask(0o077)
    stamp=str(time.time_ns())
    dest=Path.home()/(('glm-' if glm else 'stageA-')+stamp+'.tar.gz')
    paths=[]
    if glm:
        run=root/'runs/v5_control'
        assert run.is_dir()
        lock=(run/'.controller.lock').open('rb')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        paths=[root/k for k in ['study.py','protocol.py','vertex.py','run_control.py','manifest.json','control.log','parallel_v4.py','audit_v4_revision.py','analyze_control.py','evaluator_only/verified.json']]
        paths+=list((root/'runs/v4_vertex').glob('*.image.json'))+list(run.rglob('*'))
    else:paths=list((root/'state').rglob('*'))+list(root.glob('*.py'))+[root/'SHA256SUMS']
    paths=[p for p in paths if p.is_file() and not p.is_symlink() and p.suffix in {'.json','.jsonl','.csv','.sqlite','.log','.txt','.py','.patch','.sh'} or p.name in ('SHA256SUMS','STOP','HOLD') and p.is_file()]
    sig=lambda:[(p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
    before=sig()
    pattern=rb'sk-or-v1-[a-zA-Z0-9_-]{12}|ya29\.[a-zA-Z0-9_-]{15}|-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer [a-zA-Z0-9_.-]{15}'
    try:
        with tarfile.open(dest,'x:gz') as out:
            for p in paths:
                if p.is_symlink() or not p.resolve().is_relative_to(root) or re.search(pattern,p.read_bytes()):raise ValueError('Inspect privately: '+str(p))
                out.add(p,arcname=str(p.relative_to(root)),recursive=False)
        if sig()!=before:raise ValueError('snapshot changed')
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    line=hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name
    Path(str(dest)+'.sha256').write_text(line+'\n')
    print(line)
if __name__=='__main__':export(Path(sys.argv[1]).resolve(),True)
