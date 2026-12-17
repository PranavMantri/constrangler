"""Amounts in integer nanodollars. Shared local POSIX disk only."""
import contextlib,fcntl,time,sqlite3,math,os
from design import S,check
@contextlib.contextmanager
def lock(p,wait=False):
    with p.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB))
        yield
def units(x):
    check(math.isfinite(x) and x>=0,'invalid USD')
    return math.ceil(x*10**9)
@contextlib.contextmanager
def tx():
    check((S/'calls.sqlite').exists() or not any((S/k).exists() for k in ['routes.json','runs','calibration','vertex.json','ledger-created']),'Missing ledger, restore original state')
    db=sqlite3.connect(S/'calls.sqlite',timeout=60)
    try:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY, phase, cell, started, hold, charge, info, pid)')
        db.execute('CREATE TABLE IF NOT EXISTS frozen(k TEXT PRIMARY KEY,v)')
        yield db
        db.commit()
        if not (S/'ledger-created').exists():(S/'ledger-created').touch()
    finally:db.close()
def seal(k,v):
    with tx() as db:
        db.execute('INSERT OR IGNORE INTO frozen VALUES(?,?)',(k,v))
        check(db.execute('SELECT v FROM frozen WHERE k=?',(k,)).fetchone()==(v,),k+' changed')
def status(db):
    return dict(db.execute('SELECT phase,sum(coalesce(charge,hold)) FROM calls GROUP BY phase'))
def pending(db):
    return db.execute('SELECT id,cell,hold,pid FROM calls WHERE charge IS NULL').fetchall()
def clean():
    with tx() as db:check(not pending(db),f'Billing review required {pending(db)}')
def reserve(phase,cell,usd):
    h=units(usd)
    check(h>0 and phase in ('pilot','main'),'admission')
    with tx() as db:
        check(not (S/'HOLD').exists(),'review HOLD')
        b=status(db)
        check(b.get(phase,0)+h<=units(5 if phase=='pilot' else 18) and sum(b.values())+h<=units(23),'cap reached')
        return db.execute('INSERT INTO calls(phase,cell,started,hold,pid) VALUES(?,?,?,?,?)',(phase,cell,time.time(),h,os.getpid())).lastrowid
def settle(i,usd,info,manual=False):
    c=units(usd)
    with tx() as db:
        row=db.execute('SELECT hold FROM calls WHERE id=? AND charge IS NULL',(i,)).fetchone()
        check(row,'absent or already settled')
        db.execute('UPDATE calls SET charge=?,info=? WHERE id=?',(c,info,i))
        if c>row[0] or manual:(S/'HOLD').touch()
    check(c<=row[0],'charge exceeded reservation; audit')
