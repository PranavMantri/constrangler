import unittest,tempfile,os,json,subprocess,sqlite3,multiprocessing
from pathlib import Path
from unittest.mock import patch
import design,ledger,routes,runtime,run
def spend(n):
    try:ledger.reserve('pilot',str(n),1)
    except RuntimeError:return 0
    return 1
class Fixture(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s=Path(tmp.name)
        for m in [design,ledger,routes,runtime,run]:
            p=patch.object(m,'S',self.s)
            p.start()
            self.addCleanup(p.stop)
        p=patch.dict(os.environ,{'OPENROUTER_API_KEY':'fixture-only'})
        p.start()
        self.addCleanup(p.stop)
        self.r=dict(name='Wafer',tag='wafer',context=65000,p=.000001,o=.000002,cache=0,model=design.models['DeepSeek'])
    def test_manifest(self):
        design.verify()
        q=[dict(instance_id=str(i)) for i in range(500)]
        self.assertEqual(design.fresh(q),design.fresh(q[::-1]))
        for n in design.sizes:self.assertEqual(len(design.fresh(q)[1][:n*9]),9*n)
    def test_lock(self):
        with ledger.lock(self.s/'l'):
            with self.assertRaises(BlockingIOError):
                with ledger.lock(self.s/'l'):pass
    def test_race(self):
        with multiprocessing.get_context('fork').Pool(6) as pool:self.assertEqual(sum(pool.map(spend,range(18))),5)
        self.assertRaises(RuntimeError,ledger.clean)
    def test_timeout(self):
        with patch.object(routes,'request',side_effect=TimeoutError) as mock:
            self.assertRaises(TimeoutError,routes.call,'DeepSeek',self.r,'pilot','x',[],4705)
            self.assertEqual(mock.call_count,1)
        self.assertRaises(RuntimeError,ledger.clean)
        ledger.settle(1,.001,'manual receipt',True)
        ledger.clean()
        self.assertRaises(RuntimeError,ledger.settle,1,0,'duplicate')
        self.assertRaises(RuntimeError,ledger.reserve,'main','x',1)
    def test_malformed_or_drift(self):
        with patch.object(routes,'request',return_value=dict(model='wrong',usage=dict(prompt_tokens=10,completion_tokens=1,cost=.01))):
            self.assertRaises(RuntimeError,routes.call,'DeepSeek',self.r,'main','x',[],4705)
        with ledger.tx() as db:self.assertEqual(ledger.status(db),{'main':ledger.units(.01)})
        self.assertTrue((self.s/'HOLD').exists())
    def test_bad_usage(self):
        with patch.object(routes,'request',return_value={}):
            self.assertRaises(KeyError,routes.call,'DeepSeek',self.r,'main','x',[],4705)
        self.assertRaises(RuntimeError,ledger.clean)
    def test_cap(self):
        i=ledger.reserve('main','a',18)
        self.assertRaises(RuntimeError,ledger.reserve,'main','b',.01)
        self.assertRaises(RuntimeError,ledger.settle,i,19,'overrun')
        self.assertTrue((self.s/'HOLD').exists())
    def test_interrupted(self):
        (self.s/'started.json').touch()
        self.assertRaises(RuntimeError,runtime.guard,self.s)
        (self.s/'generation.json').touch()
        runtime.guard(self.s)
    def test_lost_ledger(self):
        ledger.reserve('main','x',.25)
        (self.s/'calls.sqlite').unlink()
        self.assertRaises(RuntimeError,ledger.clean)
    def test_calibration_resume(self):
        ledger.clean()
        with patch.object(routes,'get',return_value=self.r),patch.object(routes,'call',side_effect=[(dict(usage=dict(prompt_tokens=n)),0) for n in [52,103,90,103]]) as m:
            routes.calibrate('DeepSeek')
            routes.calibrate('DeepSeek')
            self.assertEqual(m.call_count,4)
            self.assertEqual(routes.neutral('DeepSeek'),design.read(design.ROOT/'neutral.json')[1])
    def test_integration(self):
        ledger.clean()
        import study
        tmp=self.s/'git'
        tmp.mkdir()
        def git(*args):return subprocess.check_output(['git',*args],cwd=tmp,text=True).strip()
        git('init','-q')
        (tmp/'m').write_text('0\n')
        git('add','m')
        git('-c','user.email=test@example.org','-c','user.name=test','commit','-qm','fixture')
        orig=study.DockerEnvironment
        class Env:
            def __init__(self,**kw):git('restore','m')
            def get_template_vars(self):return {}
            def serialize(self):return {}
            def cleanup(self):pass
            def execute(self,a):
                v=subprocess.run(['bash','-c',a['command']],cwd=tmp,capture_output=True,text=True)
                r=dict(output=v.stdout+v.stderr,returncode=v.returncode,exception_info='')
                orig._check_finished(self,r)
                return r
        calls=[]
        def fake(url,key,b):
            self.assertFalse(b['provider']['allow_fallbacks'])
            n=len(calls)%3
            calls.append(b)
            text=['bad format','edit\n```mswea_bash_command\necho 1 > m\n```','done\n```mswea_bash_command\n'+study.SUBMIT+'\n```'][n]
            return dict(provider='Wafer',model=b['model'],usage=dict(cost=.001,prompt_tokens=30,completion_tokens=5),choices=[dict(message=dict(role='assistant',content=text),finish_reason='stop')])
        def evaluate(path,iid,pred,name):
            self.assertIn('+1',design.read(Path(pred))['model_patch'])
            design.put(path/(name+'.study.json'),dict(completed_ids=[iid],resolved_ids=[iid],error_ids=[]))
            return 1
        q=dict(design.M['issues'][1],base_commit=git('rev-parse','HEAD'))
        rows=design.core()[:12]
        with patch.object(study,'DockerEnvironment',Env),patch.object(routes,'request',fake),patch.object(routes,'get',return_value=self.r),patch.object(routes,'neutral',return_value=design.read(design.ROOT/'neutral.json')[4]),patch.object(runtime,'M',{'issues':[q],'revision':'mock'}),patch.object(runtime,'image',return_value='mock'):
            with patch.object(study,'evaluate',side_effect=TimeoutError):
                self.assertRaises(TimeoutError,runtime.block,rows)
            self.assertEqual(len(calls),3)
            (self.s/'STOP').unlink()
            with patch.object(study,'evaluate',evaluate):
                runtime.block(rows,True)
                self.assertEqual(len(calls),3)
                runtime.block(rows)
                runtime.block(rows)
            self.assertEqual(len(calls),36)
            self.assertEqual([x['seed'] for x in calls],[4705]*27+[4706]*9)
            run.audit(rows,True)
if __name__=='__main__':unittest.main(verbosity=2)
