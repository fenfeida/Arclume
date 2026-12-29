"""Summarize checked-in measurements, or replay the original API calls on localhost."""
import argparse
import csv
import hashlib
import http.client
import json
from pathlib import Path
from time import perf_counter

HERE=Path(__file__).resolve().parent

def report():
    with (HERE/'windows-requests.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    with (HERE/'linux-metrics.csv').open(encoding='utf8') as f:
        linux={r["tag"]:r for r in csv.DictReader(f)}
    result={}
    for phase in ('1b','2b','3a'):
        n=104 if phase=='3a' else 36
        ref=linux['a842b' if phase=='3a' else 'b842b']
        if int(ref['rc'])!=0:raise ValueError("Linux reference incomplete")
        item={}
        # b842b is a single run, not separate cold and hot measurements.
        if phase == '1b':
            result['b842b'] = {'Linux S842': int(ref['tokens'])/float(ref['decode_s'])}
        if phase == '3a':
            item['Linux S842']=int(ref['tokens'])/float(ref['decode_s'])
        for variant in ('s842u1','250'):
            data=[r for r in rows if r['phase']==phase and r['version']==variant]
            if len(data)!=n or any(r['no_draft_match']!='1' for r in data):
                raise ValueError("Windows reference incomplete")
            item["Windows "+variant]=sum(int(r['timed_tokens'])for r in data)/sum(float(r['decode_s'])for r in data)
        result[phase]=item
    return result

def summarize_ledger(rows,ctx):
    if [r['trial'] for r in rows]!=[0,1]:
        raise ValueError("Expected two different ledger trials")
    rates=[]
    for r in rows:
        if (r['context'],r['input'],r['output'],r['cached'])!=(ctx,ctx-256,256,0):
            raise ValueError("Unexpected token counts or cache hit")
        if not r['exact'] or not r['ordered'] or r['found']!=3:
            raise ValueError("Retrieval failed")
        rates.append((r['output']-1)/(r['wall_s']-r['first_s']))
        if abs(r['tokens_per_s']-rates[-1])>.003:
            raise ValueError("Reported token rate inconsistent with timings")
    return dict(input=ctx-256,output=256,trials=2,codes=6,
                ttft_s=round(sum(r['first_s']for r in rows)/2,3),
                wall_s=round(sum(r['wall_s']for r in rows)/2,3),
                tokens_per_s=round(sum(r['tokens_per_s']for r in rows)/2,3))

def long_report():
    original=json.loads((HERE/'windows-256k-ledger.json').read_bytes())
    rebuilt=json.loads((HERE/'windows-from-source.json').read_bytes())
    data={'Windows 250 · 256K':summarize_ledger(original,262144)}
    for n in (131072,262144):
        data[f'Arclume Windows · {n//1024}K']=summarize_ledger(rebuilt[str(n)],n)
    return data

def request(q,suite,port):
    payload=json.dumps(q["body"],ensure_ascii=False).encode()
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=480)
    first=last=usage=None
    done=False
    h=hashlib.sha256()
    try:
        start=perf_counter()
        c.request('POST','/v1/chat/completions',payload,{'Content-Type':'application/json'})
        r=c.getresponse()
        if r.status!=200:raise RuntimeError(f'API HTTP {r.status}')
        for line in r:
            if not line.startswith(b'data:'):continue
            msg=line[5:].strip()
            if msg==b'[DONE]':
                done=True
                break
            data=json.loads(msg)
            if data.get('usage'):usage=data['usage']
            for choice in data.get('choices',[]):
                x=choice.get('delta',{}).get('content')
                if x:
                    last=perf_counter()-start
                    if first is None:first=last
                    h.update(x.encode('utf8'))
        end=perf_counter()-start
        if not done or not usage or first is None:
            raise RuntimeError("SSE did not complete")
    finally:c.close()
    n=usage["completion_tokens"]
    timed=q['kind']!='math' and n>=16 and last>first
    seconds=(last if suite=='b' else end)-first
    return dict(kind=q['kind'],input_tokens=usage["prompt_tokens"],output_tokens=n,ttft_s=first,
                timed_tokens=(n if suite=='b' else n-1) if timed else 0,decode_s=seconds if timed else 0,
                wall_s=end,output_sha256=h.hexdigest(),windows_no_draft_match=h.hexdigest()==q["windows_no_draft_sha256"])

def cases_for(suite, order="windows"):
    cases=[json.loads(s) for s in (HERE/f'{suite}.jsonl').read_text('utf8').splitlines() if s.strip()]
    if suite == 'b' and order == 'linux':
        # Rebuild the kind order recorded in b842b. Repeated cases keep their seed order.
        from collections import defaultdict, deque
        groups = defaultdict(deque)
        for case in cases:
            groups[case["kind"].rsplit("-", 1)[0]].append(case)
        with (HERE/'linux-requests.csv').open(encoding='utf8') as f:
            kinds = [r['kind'] for r in csv.DictReader(f) if r['tag']=='b842b']
        cases = [groups[k].popleft() for k in kinds]
        if any(groups.values()):
            raise ValueError("Unmatched Linux B requests")
    return cases


def replay(suite, port, limit=None, order="windows"):
    cases = cases_for(suite, order)
    rows=[]
    for i,case in enumerate(cases[:limit],1):
        row=request(case,suite,port)
        print(json.dumps(dict(row=i,**row)),flush=True)
        rows.append(row)
    t=sum(r['decode_s'] for r in rows)
    count=sum(r['timed_tokens'] for r in rows)
    print(json.dumps(dict(suite=suite,requests=len(rows),tokens=count,tps=count/t if t else None,
          windows_matches=sum(r['windows_no_draft_match']for r in rows))),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--long',action='store_true',help='verify and summarize the Windows ledger runs offline')
    mode.add_argument('--run',choices=['a','b','bba'],help='send real requests to an already running local engine')
    parser.add_argument('--port',type=int,default=18089)
    parser.add_argument('--one',action='store_true',help='only the first item of each requested stage')
    parser.add_argument('--order',choices=['linux','windows'],default='windows',
                        help='B case order matching the selected historical report')
    args=parser.parse_args()
    if not args.run:print(json.dumps(long_report() if args.long else report(),indent=2))
    else:
        for phase in args.run:replay(phase,args.port,1 if args.one else None, args.order)
