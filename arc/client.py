"""Streaming OpenAI-compatible client. Reports visible generation only."""
import http.client
import json
import re
import time

def counters(port):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=2)
    try:
        c.request("GET","/metrics")
        r=c.getresponse()
        s=r.read(512000).decode('utf8','replace')
        if r.status!=200:return {}
        return {k:float(v) for k,v in re.findall(r'^vllm:([a-z0-9_]+)(?:\{[^\n]*?\})? ([-0-9.e+]+)$',s,re.M) if 'per_pos' not in k}
    except (ValueError,OSError,http.client.HTTPException):return {}
    finally:c.close()

def generate(port,text,cfg,delta):
    request=dict(model="qwen4-35b-a3b",stream=True,messages=[{"role":"user","content":text}],
                 stream_options={"include_usage":True},max_tokens=cfg['limit'],
                 temperature=cfg["temperature"],top_p=cfg["top_p"],top_k=cfg["top_k"],
                 chat_template_kwargs={"enable_thinking":False})
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=480)
    payload=json.dumps(request,ensure_ascii=False).encode()
    start_metrics=counters(port)
    start=time.perf_counter()
    first=last=usage=None
    internal=done=False
    try:
        conn.request("POST","/v1/chat/completions",payload,{"Content-Type":"application/json"})
        r=conn.getresponse()
        if r.status!=200:
            raise ValueError(f"HTTP {r.status} · "+r.read(360).decode("utf8","replace"))
        for line in r:
            if not line.startswith(b'data:'):continue
            s=line[5:].strip()
            if s==b'[DONE]':
                done=True
                break
            obj=json.loads(s)
            if obj.get('error'):raise ValueError(str(obj['error'])[:270])
            if obj.get("usage"):usage=obj["usage"]
            for choice in obj.get("choices",[]):
                d=choice.get("delta",{})
                if d.get('reasoning_content') or d.get('reasoning'):internal=True
                if d.get('content'):
                    last=time.perf_counter()-start
                    if first is None:first=last
                    delta(d['content'])
        end=time.perf_counter()-start
        if not done or not usage or first is None:
            raise RuntimeError("输出不完整，请检查输入长度和引擎日志")
    finally:conn.close()
    finish=counters(port)
    def difference(k):
        if k in start_metrics and k in finish:return finish[k]-start_metrics[k]
    n=usage['completion_tokens']
    rate=(n-1)/(end-first) if not internal and n>1 and last>first else None
    proposed=difference('spec_decode_num_draft_tokens_total')
    accepted=difference('spec_decode_num_accepted_tokens_total')
    ratio=None
    if difference('generation_tokens_total')==n and proposed and accepted is not None:
        ratio=round(100*accepted/proposed,2)
    return dict(rate=round(rate,2) if rate else None,ttft=round(1000*first),accepted=ratio,
                tokens=n,prompt=usage.get("prompt_tokens"),time=time.time())
