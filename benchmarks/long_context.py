"""Check a 128K or 256K request on an already running, dedicated local instance."""
import http.client, json, time, argparse

def check(port=18089,ctx=131072):
    if ctx not in (131072,262144):raise ValueError('Choose 131072 or 262144')
    target=ctx-256
    def run(n,limit):
        token = ' wind'
        prompt = ("Read the following ledger. The first key is 741982.\n"
                  +token*(n//3)+"\nThe middle key is 286315.\n"
                  +token*(n//3)+"\nThe last key is 590427.\n"
                  +token*(n-2*(n//3))+
                  "\nReturn the first, middle and last keys in that order as three numbers separated by spaces. No explanation.")
        req=dict(model="qwen4-35b-a3b",messages=[dict(role="user",content=prompt)],
                 max_tokens=limit,temperature=0,stream=True,stream_options=dict(include_usage=True),
                 chat_template_kwargs=dict(enable_thinking=False))
        conn=http.client.HTTPConnection('127.0.0.1',port,timeout=480)
        try:
            start=time.perf_counter()
            conn.request("POST","/v1/chat/completions",json.dumps(req).encode(),{"Content-Type":"application/json"})
            r=conn.getresponse()
            if r.status!=200:raise RuntimeError(str(r.status)+' '+r.read(330).decode(errors='replace'))
            usage=None;parts=[];first=None;done=False
            for line in r:
                if not line.startswith(b'data:'):continue
                payload=line[5:].strip()
                if payload==b'[DONE]':done=True;break
                data=json.loads(payload)
                if data.get('error'):raise RuntimeError(str(data['error'])[:200])
                if data.get('usage'):usage=data['usage']
                for choice in data.get('choices',[]):
                    part=choice.get('delta',{}).get('content')
                    if part:
                        if first is None:first=time.perf_counter()-start
                        parts.append(part)
            end=time.perf_counter()-start
            if not done or not usage or not parts:raise RuntimeError("incomplete response")
            txt=''.join(parts)
            import re
            return dict(input=usage['prompt_tokens'],output=usage['completion_tokens'],
                        first_s=round(first,4),wall_s=round(end,4),
                        exact=re.findall(r'\d+',txt)==['741982','286315','590427'])
        finally:conn.close()
    small=run(300,32)
    n=target-small['input']+300
    if not target-500<n<target+160:raise RuntimeError("Unexpected tokenizer")
    result=run(n,256)
    print(json.dumps(result),flush=True)
    if result["input"]!=target or not result["exact"]:raise RuntimeError("long-context check failed")
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=18089)
    p.add_argument('--ctx',type=int,choices=(131072,262144),default=131072)
    args=p.parse_args()
    check(args.port,args.ctx)
