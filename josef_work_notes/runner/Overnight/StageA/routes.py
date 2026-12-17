"""Explicit routing, one HTTP attempt per reservation. No credentials on disk."""
import os,subprocess,json,time,math
from design import ROOT,S,read,put,freeze,sha,models,check
import ledger
API='https://openrouter.ai/api/v1'
project=read(ROOT/'history/control_protocol.json')['project']
vertex='https://aiplatform.googleapis.com/v1/projects/'+project+'/locations/global/endpoints/openapi'
def token(f):
    if f!='GLM':return os.environ['OPENROUTER_API_KEY']
    check(os.getenv('GOOGLE_CLOUD_PROJECT')==project,'project not enabled')
    return subprocess.check_output(['gcloud','auth','application-default','print-access-token'],text=True,timeout=45).strip()
def request(url,key,body=None):
    import requests
    with requests.Session() as h:
        h.trust_env=False
        r=h.request('GET' if body is None else 'POST',url,headers={'Authorization':'Bearer '+key},
                    json=body,timeout=300 if url.startswith(vertex) else 120,allow_redirects=False)
        check(r.status_code==200,'HTTP '+str(r.status_code))
        return r.json()
def options(f):
    data=request(API+'/models/'+models[f]+'/endpoints',token(f))['data']
    check(data['id']==models[f],'model mismatch')
    out=[]
    for e in data['endpoints']:
        name=e.get('provider_name')
        tag=e.get('tag') or e.get('provider_slug')
        pr=e['pricing']
        params=set(e.get('supported_parameters') or [])
        if name not in read(ROOT/'history/routes.json')[f] or not tag:continue
        if not {'seed','temperature','max_tokens'}<=params:continue
        if (e.get('max_completion_tokens') or 1024)<1024:continue
        if any(float(v or 0)>0 for k,v in pr.items() if k not in ('prompt','completion','input_cache_read','image','audio','web_search','input_audio_cache_read')):continue
        p,o=float(pr['prompt']),float(pr['completion'])
        ctx=int(e.get('context_length') or data['context_length'])
        if not (0<p<1 and 0<o<1 and 1024<ctx and float(pr.get('input_cache_read') or 0)<=p):continue
        out.append(dict(model=models[f],name=name,tag=tag,p=p,o=o,context=ctx,cache=float(pr.get('input_cache_read') or 0),quant=e.get('quantization'),reasoning='reasoning' in params))
    return out
def select(tags):
    result={}
    for f,t in zip(['DeepSeek','Gemma'],tags,strict=True):
        opts=[x for x in options(f) if x['tag']==t]
        check(len(opts)==1,'missing or ambiguous route '+f)
        result[f]=opts[0]
    freeze(S/'routes.json',result)
    ledger.seal('routes',sha(S/'routes.json'))
def get(f,live=False):
    p=S/('vertex.json' if f=='GLM' else 'routes.json')
    ledger.seal('vertex' if f=='GLM' else 'routes',sha(p))
    x=read(p)[f]
    if live and f!='GLM':check(x in options(f),'changed route/pricing '+f)
    return x
def enable_vertex(p,c,o,ctx):
    check(token('GLM') and 0<c<=p and o>0 and ctx>1024,'check prices and credentials')
    freeze(S/'vertex.json',{'GLM':dict(model=models['GLM'],name='Vertex',tag=project,p=p/1e6,cache=c/1e6,o=o/1e6,context=ctx)})
    get('GLM')
def call(f,route,phase,cell,messages,seed,cal=False):
    key=token(f)
    n=1 if cal else 1024
    body=dict(messages=messages,model=models[f],temperature=0 if cal else 0.6,seed=seed,max_tokens=n,stream=False)
    if f=='GLM':
        body.update(chat_template_kwargs={'enable_thinking':False})
    else:
        body.update(reasoning={'enabled':False},provider=dict(only=[route['tag']],allow_fallbacks=False,require_parameters=True,
            max_price=dict(prompt=route['p']*1e6+1e-9,completion=route['o']*1e6+1e-9)))
    hold=1.1*(route['context']*route['p']+n*route['o'])+.00001
    i=ledger.reserve(phase,cell,hold)
    try:
        data=request((vertex if f=='GLM' else API)+'/chat/completions',key,body)
        u=data['usage']
        p,o=u['prompt_tokens'],u['completion_tokens']
        c=(u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
        check(all(type(x)==int for x in [p,o,c]) and 0<=c<=p<=route['context'] and p>0 and 0<=o<=n,'usage')
        cost=((p-c)*route['p']+c*route['cache']+o*route['o']) if f=='GLM' else float(u['cost'])
        details=dict(id=data.get('id'),model=data.get('model'),provider=data.get('provider'),usage=u,route=route,seed=seed,at=time.time(),weight=(data.get('metadata') or {}).get('weight_version'))
        ledger.settle(i,cost,json.dumps(details))
        check(data['model']==models[f] and (f=='GLM' or data['provider']==route['name']),'provider/model drift')
        msg=data['choices'][0]['message']
        check(not any(msg.get(k) for k in ['reasoning','reasoning_content','reasoning_details']) and not (u.get('completion_tokens_details') or {}).get('reasoning_tokens'),'reasoning detected')
        check(cal or isinstance(msg.get('content'),str),'missing text')
        return data,cost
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
