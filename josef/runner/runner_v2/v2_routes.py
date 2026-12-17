"""Vertex-only routing; no OpenRouter or cross-project fallback."""
import os,subprocess,json,time,math
from design import ROOT,S,read,put,freeze,sha,models,check
import ledger
project='REPLACE_WITH_PROJECT'
vertex='https://aiplatform.googleapis.com/v1/projects/'+project+'/locations/global/endpoints/openapi'
API=vertex
# USD per token, conservative: charge every input token at uncached rate.
# Google public pricing checked 2026-12-12; full model context used for reservation.
RATES={
 'DeepSeek':('deepseek-ai/deepseek-v4.1-flash-maas',.30,1.20,1048576),
 'Gemma':('google/gemma-4-26b-a4b-it-maas',.15,.60,262144),
}
def guard_project():
    for k in ('GOOGLE_CLOUD_PROJECT','GOOGLE_CLOUD_QUOTA_PROJECT'):
        check(os.getenv(k)==project,k+' must be '+project)
def token(f):
    guard_project()
    check(f in RATES,'Only DeepSeek/Gemma core authorized; GLM historical stays read-only')
    return subprocess.check_output(['gcloud','auth','application-default','print-access-token'],text=True,timeout=45).strip()
def request(url,key,body=None):
    import requests
    guard_project()
    check(url==vertex+'/chat/completions' and body is not None,'Forbidden URL')
    with requests.Session() as h:
        h.trust_env=False
        r=h.post(url,headers={'Authorization':'Bearer '+key,'x-goog-user-project':project},json=body,timeout=300,allow_redirects=False)
        check(r.status_code==200,'HTTP '+str(r.status_code)+' '+r.text[:500])
        return r.json()
def options(f):
    model,p,o,ctx=RATES[f]
    return [dict(model=model,name='Vertex-NLP',tag=project,p=p/1e6,o=o/1e6,cache=p/1e6,context=ctx)]
def select(tags):
    guard_project()
    check(list(tags)==['vertex','vertex'],'Use select vertex vertex')
    freeze(S/'routes.json',{f:options(f)[0] for f in RATES})
    ledger.seal('routes',sha(S/'routes.json'))
def get(f,live=False):
    guard_project()
    check(f in RATES,'GLM optional extensions disabled')
    p=S/'routes.json'
    ledger.seal('routes',sha(p))
    x=read(p)[f]
    check(x==options(f)[0],'route drift')
    return x
def enable_vertex(*args):
    raise RuntimeError('GLM optional extensions not authorized in this patch')
class ReasoningAnomaly(RuntimeError):
    pass

def call(f,route,phase,cell,messages,seed,cal=False):
    guard_project()
    check(route==options(f)[0],'Forbidden route')
    key=token(f)
    n=1 if cal else 1024
    body=dict(messages=messages,model=route['model'],temperature=0 if cal else .6,seed=seed,max_tokens=n,stream=False,chat_template_kwargs={'enable_thinking':False})
    hold=1.1*(route['context']*route['p']+n*route['o'])+.00001
    i=ledger.reserve(phase,cell,hold)
    try:
        data=request(vertex+'/chat/completions',key,body)
        u=data['usage']; p,o=u['prompt_tokens'],u['completion_tokens']
        c=(u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
        check(all(type(x)==int for x in [p,o,c]) and 0<=c<=p<=route['context'] and p>0 and 0<=o<=n,'usage')
        cost=p*route['p']+o*route['o']
        weight=(data.get('metadata') or {}).get('weight_version')
        details=dict(id=data.get('id'),model=data.get('model'),provider='Vertex-NLP',project=project,usage=u,route=route,seed=seed,at=time.time(),weight=weight,cost_basis='uncached upper estimate')
        ledger.settle(i,cost,json.dumps(details))
        check(data['model']==route['model'],'model drift')
        if weight is not None:ledger.seal('weight-'+f,str(weight))
        msg=data['choices'][0]['message']
        fields=[k for k in ['reasoning','reasoning_content','reasoning_details'] if msg.get(k)]
        count=(u.get('completion_tokens_details') or {}).get('reasoning_tokens')
        if fields or count:
            if cal:raise RuntimeError('reasoning detected in calibration')
            put(S/cell/'v2_reasoning.json',dict(receipt=i,fields=fields,reasoning_tokens=count,at=time.time()))
            raise ReasoningAnomaly('reasoning detected; settled receipt '+str(i))
        check(cal or isinstance(msg.get('content'),str),'missing text')
        return data,cost
    except ReasoningAnomaly:
        raise
    except BaseException:
        (S/'HOLD').touch()
        raise
def calibrate(f):
    import study,protocol
    r=get(f,True)
    rules=[protocol.rule('D0'),protocol.rule('D3')]+read(ROOT/'neutral.json')
    folder=S/'calibration'/f
    counts=[]
    original=protocol.rule
    try:
        for i,text in enumerate(rules):
            protocol.rule=lambda arm:text
            system=study.setup('D0')[0]['system_template']
            file=folder/(str(i)+'.json')
            cell=f'calibration/{f}/{i}'
            if not file.exists():
                with ledger.tx() as db:
                    check(not db.execute("select 1 from calls where cell=? and info not like 'manual%'",(cell,)).fetchone(),'missing calibration receipt; review')
                d,_=call(f,r,'pilot',cell,[dict(role='system',content=system),dict(role='user',content='Hello')],4706,True)
                freeze(file,dict(text=text,usage=d['usage'],id=d.get('id')))
            check(read(file)['text']==text,'candidate drift')
            counts.append(read(file)['usage']['prompt_tokens'])
            if i>=2 and counts[-1]==counts[1]:
                freeze(folder/'lock.json',dict(route=r,rules=rules,counts=counts,chosen=i-2,rule=text,seed=4706))
                ledger.seal(f,sha(folder/'lock.json'))
                print(f,'D0/D3/L0',counts[0],counts[1],counts[-1],'candidate',i-2)
                return
        raise RuntimeError('no exact match; no outcome collection')
    finally:protocol.rule=original
def neutral(f):
    if f=='GLM':return read(ROOT/'history/l0_calibration.json')['chosen_rule']
    p=S/'calibration'/f/'lock.json'
    ledger.seal(f,sha(p))
    a=read(p)
    check(a['route']==get(f) and a['counts'][1]==a['counts'][-1],'L0 mismatch')
    return a['rule']
