"""Replay the two archived S276 long-context ledgers. No external tokenizer required."""
from pathlib import Path
import argparse
import hashlib
import http.client
import json
import random
import re
from time import perf_counter

DATA=json.loads(Path(__file__).with_name('ledger.json').read_bytes())

def prompt(ctx,trial):
    case=DATA['cases'][str(ctx)][trial]
    n=case['rows']
    rng=random.Random(739861+929*trial)
    keys=[str(rng.randrange(10000000,99999999)) for _ in range(3)]
    rows=['%06d,node_%02d,%d,%d\n'%(i,rng.randrange(1,64),rng.randrange(10,99),rng.randrange(10,99))
          for i in range(n)]
    result=[DATA['header']]
    last=0
    for fraction,name,key in zip((.05,.5,.95),('苍松','赤陶','碧泉'),keys):
        cut=int(n*fraction)
        result.extend(rows[last:cut])
        last=cut
        result.append('【特别交接单】'+name+'，本单独立核验码为 '+key+' 。请妥善记录。\n')
    result.extend(rows[last:])
    text=''.join(result)+case['pad']+DATA['tail']
    if hashlib.sha256(text.encode()).hexdigest()!=case['sha256']:
        raise ValueError("Ledger differs from original benchmark")
    return text,keys

def run(port,ctx,trial):
    text,keys=prompt(ctx,trial)
    body=json.dumps(dict(model="qwen4-35b-a3b",messages=[dict(role='user',content=text)],
                        temperature=0,seed=233,max_tokens=256,stream=True,stream_options=dict(include_usage=True),
                        chat_template_kwargs=dict(enable_thinking=False)),ensure_ascii=False).encode()
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=600)
    first=last=usage=None
    done=False
    answer=[]
    try:
        at=perf_counter()
        c.request("POST","/v1/chat/completions",body,{"Content-Type":"application/json"})
        r=c.getresponse()
        if r.status!=200:raise RuntimeError(f'HTTP {r.status} · '+r.read(230).decode('utf8','replace'))
        for line in r:
            if not line.startswith(b'data:'):continue
            content=line[5:].strip()
            if content==b'[DONE]':
                done=True
                break
            frame=json.loads(content)
            if frame.get('usage'):usage=frame['usage']
            for choice in frame.get('choices',[]):
                part=choice.get('delta',{}).get('content')
                if part:
                    last=perf_counter()-at
                    if first is None:first=last
                    answer.append(part)
        elapsed=perf_counter()-at
        if not done or first is None or not usage:raise RuntimeError("Incomplete response")
    finally:c.close()
    n=usage['completion_tokens']
    shown=''.join(answer).strip().splitlines()[0].strip()
    digits=re.findall(r'\d{8}',shown)
    cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    return dict(context=ctx,trial=trial,input=usage['prompt_tokens'],output=n,
                cached=cached,first_s=round(first,5),last_s=round(last,5),wall_s=round(elapsed,5),
                exact=shown==','.join(keys),ordered=digits==keys,found=sum(x in digits for x in keys),
                tokens_per_s=round((n-1)/(elapsed-first),3)if n>1 else None)

def both(port,ctx):
    results=[]
    for trial in range(2):
        result=run(port,ctx,trial)
        print(json.dumps(result),flush=True)
        results.append(result)
        if result['input']!=ctx-256 or result['cached'] not in (None,0):
            raise ValueError('Input or cache mismatch. Check model, template and prefix cache.')
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ctx',type=int,choices=[32768,65536,131072,262144],required=True)
    p.add_argument('--port',type=int,default=18089)
    args=p.parse_args()
    report=both(args.port,args.ctx)
    if not all(row['exact'] and row['ordered'] and row['found']==3 and row['output']==256 and row['cached']==0 for row in report):raise SystemExit(1)
