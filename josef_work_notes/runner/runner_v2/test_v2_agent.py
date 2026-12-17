"""Mock API and environment; real installed mini-SWE-agent. No network/Docker calls."""
import unittest,subprocess
from pathlib import Path
from unittest.mock import patch
from test_v2 import Tests,d,rt,v2,vr,v1
class AgentIntegration(Tests):
    def test_real_agent_retry(self):
        import study
        repo=self.s/'git';repo.mkdir()
        def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
        git('init','-q');(repo/'m').write_text('0\n');git('add','m');git('-c','user.email=test@example.org','-c','user.name=test','commit','-qm','fixture')
        original=study.DockerEnvironment
        class Env:
            def __init__(self,**kw):git('restore','m')
            def get_template_vars(self):return {}
            def serialize(self):return {}
            def cleanup(self):pass
            def execute(self,a):
                v=subprocess.run(['bash','-c',a['command']],cwd=repo,capture_output=True,text=True)
                r=dict(output=v.stdout+v.stderr,returncode=v.returncode,exception_info='');original._check_finished(self,r);return r
        calls=[]
        def fake(url,key,b):
            self.assertEqual(b['chat_template_kwargs'],{'enable_thinking':False})
            self.assertEqual(b['seed'],4705)
            n=len(calls);calls.append(b)
            if n==0:return self.response(True)
            text=['bad format','edit\n```mswea_bash_command\necho 1 > m\n```','done\n```mswea_bash_command\n'+study.SUBMIT+'\n```'][(n-1)%3]
            return dict(model=b['model'],usage=dict(prompt_tokens=30,completion_tokens=5),choices=[dict(message=dict(role='assistant',content=text),finish_reason='stop')])
        def evaluate(path,iid,pred,name):
            self.assertIn('+1',d.read(Path(pred))['model_patch'])
            d.put(path/(name+'.study.json'),dict(completed_ids=[iid],resolved_ids=[iid],error_ids=[]));return 1
        row=self.row;q=dict(next(x for x in d.M['issues'] if x['instance_id']==row[3]),base_commit=git('rev-parse','HEAD'));m={'issues':[q],'revision':'mock'}
        with patch.object(study,'DockerEnvironment',Env),patch.object(study,'evaluate',evaluate),patch.object(vr,'request',fake),patch.object(vr,'get',return_value=self.r),patch.object(vr,'neutral',return_value='fixture'),patch.object(d,'M',m),patch.object(rt,'M',m),patch.object(rt,'image',return_value='mock'):
            v2.work([row]);self.assertEqual(v2.archive_count(row),1);self.assertEqual(len(calls),4);v1.audit([row],True)
            v2.work([row]);self.assertEqual(len(calls),4)
if __name__=='__main__':
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AgentIntegration)).wasSuccessful())
