import unittest,tempfile,os,sys,types
from pathlib import Path
from unittest.mock import patch
import design as d,ledger,runtime as rt,v2,v2_routes as vr,run as v1
class Tests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.s=Path(t.name)
        for m in [d,ledger,rt,v2,vr,v1]:
            p=patch.object(m,'S',self.s);p.start();self.addCleanup(p.stop)
        p=patch.dict(os.environ,{'GOOGLE_CLOUD_PROJECT':vr.project,'GOOGLE_CLOUD_QUOTA_PROJECT':vr.project});p.start();self.addCleanup(p.stop)
        p=patch.object(vr,'token',return_value='test');p.start();self.addCleanup(p.stop)
        self.row=d.core()[72];self.dir=rt.dest(self.row);self.rel=str(self.dir.relative_to(self.s));self.r=vr.options(self.row[2])[0]
        ledger.clean()
    def response(self,reason=False):
        return dict(model=self.r['model'],usage=dict(prompt_tokens=10,completion_tokens=2),choices=[dict(message=dict(content='test',**({'reasoning_content':'x'} if reason else {})))])
    def attempt(self):
        d.put(self.dir/'started.json',{})
        with patch.object(vr,'request',return_value=self.response(True)):
            with self.assertRaises(vr.ReasoningAnomaly):vr.call(self.row[2],self.r,'main',self.rel,[],4705)
    def test_reasoning_receipt_and_archive(self):
        self.attempt();self.assertFalse((self.s/'HOLD').exists());ledger.clean();v2.archive(self.row)
        self.assertFalse(self.dir.exists());self.assertEqual(v2.archive_count(self.row),1)
        with ledger.tx() as db:self.assertEqual(db.execute('select count(*) from calls where cell=?',(self.rel,)).fetchone()[0],0)
        self.attempt();v2.archive(self.row);self.assertEqual(v2.archive_count(self.row),2)
        with ledger.tx() as db:self.assertEqual(db.execute('select count(*) from calls').fetchone()[0],2)
    def test_normal(self):
        with patch.object(vr,'request',return_value=self.response()):vr.call(self.row[2],self.r,'main',self.rel,[],4705)
        ledger.clean();self.assertFalse((self.dir/'v2_reasoning.json').exists())
    def test_network_halts(self):
        with patch.object(vr,'request',side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):vr.call(self.row[2],self.r,'main',self.rel,[],4705)
        self.assertTrue((self.s/'HOLD').exists());self.assertRaises(RuntimeError,ledger.clean)
    def test_drift_halts(self):
        a=self.response(True);a['model']='bad'
        with patch.object(vr,'request',return_value=a):
            with self.assertRaises(RuntimeError):vr.call(self.row[2],self.r,'main',self.rel,[],4705)
        self.assertTrue((self.s/'HOLD').exists());self.assertFalse((self.dir/'v2_reasoning.json').exists())
    def test_groups(self):
        rows=d.core()[:96];groups=list(v2.groups(rows));self.assertEqual(len(groups),4);self.assertTrue(all(len(x)==2 and all(len(b)==12 for b in x) for x in groups))
        self.assertEqual([r for g in groups for b in g for r in b],rows)
    def test_incomplete_archive(self):
        d.put(self.s/'interrupted'/'1'/'reason.json',dict(v2_reasoning=True,cell=self.rel))
        self.assertRaises(RuntimeError,v2.archive_count,self.row)
    def test_worker_quarantine_continues(self):
        rows=d.core()[72:74];second=rt.dest(rows[1]);study=types.SimpleNamespace(setup=lambda:None,LitellmTextbasedModel=None,evaluate=lambda:None);protocol=types.SimpleNamespace(rule=lambda a:'fixture')
        attempts=[]
        def play(q,arm,image):
            row=next(r for r in rows if r[4]==arm);p=rt.dest(row);attempts.append(arm)
            if row==self.row:self.attempt()
            else:d.put(p/'result.json',{})
            # self.attempt expects the exception; reproduce propagation in fake agent
            if row==self.row:raise vr.ReasoningAnomaly('fixture')
        study.play=play
        with patch.dict(sys.modules,{'study':study,'protocol':protocol}),patch.object(vr,'get',return_value=self.r),patch.object(rt,'image',return_value='fixture'),patch.object(rt,'install'),patch.object(rt,'validate'):
            v2.work(rows)
        self.assertEqual(attempts,[rows[0][4],rows[0][4],rows[1][4]]);self.assertTrue((second/'result.json').exists());self.assertFalse((self.s/'STOP').exists())
if __name__=='__main__':unittest.main(verbosity=2)
