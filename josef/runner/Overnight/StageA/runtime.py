import os,time,subprocess,shutil,importlib.metadata,platform,json
from design import *
import ledger,routes
os.environ.update(LITELLM_LOCAL_MODEL_COST_MAP='True',MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT='1',MSWEA_SILENT_STARTUP='1')
def shell(*args):
    return subprocess.check_output(args,timeout=90,text=True).strip()
def image(iid,fresh=False,pull=False):
    tag='swebench/sweb.eval.x86_64.'+iid.replace('__','_1776_')+':latest'
    if fresh and pull and subprocess.run(['docker','image','inspect',tag],capture_output=True).returncode:
        subprocess.run(['docker','pull',tag],check=True,timeout=1800)
    digest=shell('docker','image','inspect','--format','{{.Id}}',tag)
    p=(S/'images' if fresh else ROOT/'images')/(iid+'.image.json')
    if fresh and pull:freeze(p,dict(digest=digest,tag=tag))
    check(read(p)==dict(digest=digest,tag=tag),'image drift '+iid)
    return digest
def host():
    for name,v in read(ROOT/'images/protocol.json')['versions'].items():
        check(importlib.metadata.version(name)==v,name+' expected '+v)
    import study
    check(platform.machine()=='x86_64' and shell('docker','info','--format','{{.Architecture}}') in ('amd64','x86_64'),'x86 required')
    mem=int(Path('/proc/meminfo').read_text().split()[1])/2**20
    free=shutil.disk_usage(ROOT).free/2**30
    print('CPU',os.cpu_count(),'RAM GiB',round(mem,1),'disk free GiB',round(free,1),'key present',bool(os.getenv('OPENROUTER_API_KEY')))
    check(free>=10 and mem>=7 and os.cpu_count()>=2,'host limits')
    for q in M['issues'][1:]:image(q['instance_id'])
    print('50 image IDs matched')
def dest(row):
    s,j,f,i,a,seed=row
    return S/'runs'/s/f/i/a
def guard(d):
    if not (d/'generation.json').exists():
        check(not any((d/t).exists() for t in ['started.json','trajectory.json','result.json','prediction.jsonl']),'interrupted '+str(d))
def validate(d,row):
    s,j,f,i,a,seed=row
    r=read(d/'result.json')
    t=read(d/'trajectory.json')
    turns=read(d/'turns.json')
    check((r['model'],r['instance_id'],r['arm'])==(models[f],i,a),'identity')
    check(r['steps']==len(turns)>0 and r['success'] in [0,1] and r['official']==r['patch']==bool((t['info']['submission'] or '').strip()),'result integrity')
    if r['patch']:
        rep=read(d/'verified.json')
        check(rep['issue']==i and rep['score']==r['success'] and rep['prediction']==sha(d/'prediction.jsonl'),'evaluation')
        path=d/rep['folder']/(a.lower()+'.study.json')
        check(sha(path)==rep['report'] and i in read(path)['resolved_ids' if r['success'] else 'unresolved_ids'],'report drift')
    else:check(r['success']==0,'empty patch')
    return r
def install(study,protocol,base_setup,base_rule,base_model,base_eval,row,route,iid_image):
    import litellm
    s,j,f,i,a,seed=row
    d=dest(row)
    phase='pilot' if s=='core' and j<=3 else 'main'
    l0=routes.neutral(f)
    study.MODEL=models[f]
    study.RUN=d.parents[1]
    study.DATA=S/'fresh_gold.json' if s=='fresh' else ROOT/'evaluator_only/verified.json'
    protocol.rule=lambda name:l0 if name=='L0' else base_rule({'D0r':'D0','D3r':'D3'}.get(name,name))
    def setup(name):
        ac,mc,ec=base_setup(name)
        kw=mc['model_kwargs']
        kw.update(seed=seed)
        if f=='GLM':kw.update(api_base=routes.vertex,extra_body={'chat_template_kwargs':{'enable_thinking':False}})
        else:kw['extra_body']['provider'].update(only=[route['tag']],allow_fallbacks=False)
        check((ac['step_limit'],ac['wall_time_limit_seconds'],kw['temperature'],kw['max_tokens'])==(50,1800,.6,1024),'protocol drift')
        return ac,mc,ec
    class Adapter(base_model):
        abort_exceptions=base_model.abort_exceptions+[Exception]
        def _query(self,messages,**kwargs):
            data,self.price=routes.call(f,route,phase,str(d.relative_to(S)),messages,seed)
            if not hasattr(self,'first_input'):
                self.first_input=data['usage']['prompt_tokens']
                if a in ('D3r','L0'):
                    freeze(d.parent/'equal_input.json',self.first_input)
            return litellm.ModelResponse(**data)
        def _calculate_cost(self,response):return dict(cost=self.price)
    def evaluate(path,iid,pred,name):
        with ledger.lock(S/'evaluation.lock',True):
            check(image(iid,s=='fresh')==iid_image,'wrong evaluator image')
            fp=path/'verified.json'
            if fp.exists():
                record=read(fp)
                check(record['prediction']==sha(Path(pred)),'changed prediction')
                return record['score']
            attempt=path/('evaluation_'+str(time.time_ns()))
            attempt.mkdir()
            score=base_eval(attempt,iid,pred,name)
            report=attempt/(name+'.study.json')
            val=read(report)
            check(val['completed_ids']==[iid] and not val['error_ids'],'incomplete report')
            freeze(fp,dict(folder=attempt.name,report=sha(report),prediction=sha(Path(pred)),issue=iid,score=score))
            return score
    study.setup=setup
    study.evaluate=evaluate
    study.LitellmTextbasedModel=Adapter
def block(rows,evaluate_only=False):
    import study,protocol
    original=(study.setup,protocol.rule,study.LitellmTextbasedModel,study.evaluate)
    s,j,f,i,_,_=rows[0]
    issues=read(S/'fresh.json')['issues'] if s=='fresh' else M['issues']
    q=next(x for x in issues if x['instance_id']==i)
    try:
        route=routes.get(f)
        for row in rows:
            d=dest(row)
            if (d/'result.json').exists():
                validate(d,row)
                continue
            if evaluate_only and not (d/'generation.json').exists():continue
            if not evaluate_only and any((S/k).exists() for k in ('STOP','HOLD')):return
            guard(d)
            if evaluate_only:check((d/'generation.json').is_file() and (d/'trajectory.json').is_file(),'evaluation only')
            check(shutil.disk_usage(ROOT).free>8*2**30,'disk low')
            digest=image(i,s=='fresh')
            install(study,protocol,*original,row,route,digest)
            freeze(d/'batch.json',dict(row=row,image=digest,route=route,rule=protocol.rule(row[4]),revision=M['revision']))
            if not (d/'begin.json').exists():put(d/'begin.json',time.time())
            study.play(q,row[4],digest)
            validate(d,row)
            put(d/'end.json',time.time())
            print('completed',row,flush=True)
    except BaseException:
        (S/'STOP').touch()
        raise
    finally:study.setup,protocol.rule,study.LitellmTextbasedModel,study.evaluate=original
