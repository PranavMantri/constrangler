import re, numpy as np, pandas as pd
editpat=r'\b(?:apply_patch|patch -p|sed\s+-i|perl\s+-\w*i|write_text|write_bytes|writelines|tee\s+[^-]|git apply)\b|\.write\s*\(|open\([^\n]{1,180}?,\s*["\'][wax]|(?:cat|echo|printf)[^\n]*?(?<![2>])>{1,2}\s*(?!/dev/)[\w./-]+'
testpat=r'\b(?:pytest|py\.test|runtests\.py|unittest|tox|manage\.py\s+test|python\s+-m\s+test)\b'
searchpat=r'(?:^|[\s;&|])(?:rg|grep|ag|find|git grep)(?:\s|$)'
readpat=r'(?:^|[\s;&|])(?:cat|head|tail|sed|awk|nl|ls|less|git diff|git show)(?:\s|$)'
def parse(tr):
    obs=[]; seen=set(); search_seen=set()
    for m in tr['messages']:
        e=m.get('extra') or {}
        if 'returncode' in e and obs:
            obs[-1]['bad_rc']=int(e['returncode']!=0)
            continue
        rejected=e.get('interrupt_type')=='FormatError'
        if not rejected and m['role']!='assistant':continue
        msg=e.get('model_response','') if rejected else m.get('content','')
        cmd='' if rejected else '\n'.join(a.get('command','') for a in e.get('actions',[]))
        cmd=cmd.strip()
        key=re.sub(r'^cd /testbed\s*&&\s*','',cmd)
        def match(p):return bool(re.search(p,cmd,re.I))
        submit='COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in cmd
        edit=match(editpat) and not submit
        test=match(testpat) and not submit
        search=match(searchpat) and not submit
        cat=('rejected' if rejected else 'submit' if submit else 'edit' if edit else 'test' if test else 'search' if search else 'inspect' if match(readpat) else 'other')
        usage=(e.get('response') or {}).get('usage') or {}
        note=(msg or '').split('```mswea_bash_command')[0]
        headings=re.findall(r'(?im)^\s*(?:[#*]+\s*)?(evidence|hypothesis|plan|check|next action|state|action)\s*:',note)
        obs.append(dict(headings=len(headings),lines=len(note.splitlines()),cat=cat,edit=int(edit),test=int(test),search=int(search),repeat=int(bool(key) and key in seen),repeat_search=int(search and key in search_seen),bad_rc=0,
              input=usage.get('prompt_tokens',np.nan),output=usage.get('completion_tokens',np.nan),words=len((msg or '').split('```mswea_bash_command')[0].split()),
              chars=len(cmd),chains=len(re.findall(r'&&|\|\|',cmd)),rejected=int(rejected)))
        if key:seen.add(key)
        if search:search_seen.add(key)
    b=pd.DataFrame(obs)
    return b
