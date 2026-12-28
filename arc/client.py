"""OpenAI-compatible streaming client. Streaming counters come from the engine, not SSE chunk counts."""
from collections import deque
import http.client
import json
import re
import time


def counters(port, timeout=2):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        c.request("GET", "/metrics")
        r = c.getresponse()
        s = r.read(512000).decode('utf8', 'replace')
        if r.status != 200:
            return {}
        return {k: float(v) for k, v in re.findall(
            r'^vllm:([a-z0-9_]+)(?:\{[^\n]*?\})? ([-0-9.e+]+)$', s, re.M) if 'per_pos' not in k}
    except (ValueError, OSError, http.client.HTTPException):
        return {}
    finally:
        c.close()


def difference(start, end, k):
    if k in start and k in end:
        return int(end[k] - start[k])


def acceptance(start, end):
    proposed = difference(start, end, 'spec_decode_num_draft_tokens_total')
    accepted = difference(start, end, 'spec_decode_num_accepted_tokens_total')
    if proposed and accepted is not None and 0 <= accepted <= proposed:
        return round(100 * accepted / proposed, 2)


class LiveMetrics:
    """Sample the single-slot engine over a rolling one-second window."""
    def __init__(self, baseline):
        self.baseline = baseline
        self.samples = deque()
        self.last = None
        self.exclusive = not any(baseline.get(k, 0) for k in ('num_requests_running', 'num_requests_waiting'))

    def read(self, current, now, ttft):
        if current.get('num_requests_waiting', 0) or current.get('num_requests_running', 0) > 1:
            self.exclusive = False
        starts = difference(self.baseline, current, 'time_to_first_token_seconds_count')
        if starts is not None and starts > 1:
            self.exclusive = False
        n = difference(self.baseline, current, 'generation_tokens_total')
        prompt = difference(self.baseline, current, 'prompt_tokens_total')
        if not self.exclusive or n is None or n < 0 or not prompt or prompt < 0:
            return dict(ttft=ttft)
        if self.samples and (n < self.samples[-1][1] or prompt != self.last):
            self.exclusive = False
            return dict(ttft=ttft)
        self.last = prompt
        self.samples.append((now, n))
        while len(self.samples) > 2 and now - self.samples[1][0] >= 1:
            self.samples.popleft()
        t0, n0 = self.samples[0]
        rate = round((n - n0) / (now - t0), 2) if now - t0 >= .12 else None
        return dict(prompt=prompt, tokens=n, ttft=ttft, rate=rate, accepted=acceptance(self.baseline, current))


def generate(port, messages, cfg, delta, progress=None):
    request = dict(model="qwen4-35b-a3b", stream=True, messages=messages,
                   stream_options={"include_usage": True}, max_tokens=cfg['limit'],
                   temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
                   chat_template_kwargs={"enable_thinking": False})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=480)
    payload = json.dumps(request, ensure_ascii=False, separators=(',', ':')).encode()
    start_metrics = counters(port)
    live = LiveMetrics(start_metrics)
    start = time.perf_counter()
    next_sample = 0
    first = last = usage = reason = None
    internal = done = False
    try:
        conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            detail = r.read(600).decode("utf8", "replace")
            if r.status == 400 and "maximum context length" in detail:
                raise ValueError('对话与输出上限超过当前窗口，请缩短问题、调低输出上限或新建对话')
            raise ValueError(f"HTTP {r.status} · " + detail[:320])
        for line in r:
            if not line.startswith(b'data:'):
                continue
            s = line[5:].strip()
            if s == b'[DONE]':
                done = True
                break
            obj = json.loads(s)
            if obj.get('error'):
                raise ValueError(str(obj['error'])[:270])
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                d = choice.get("delta", {})
                if choice.get('finish_reason'):
                    reason = choice['finish_reason']
                if d.get('reasoning_content') or d.get('reasoning'):
                    internal = True
                if d.get('content'):
                    last = time.perf_counter() - start
                    if first is None:
                        first = last
                    delta(d['content'])
                    if progress and not internal and last >= next_sample:
                        snapshot = counters(port, timeout=.20)
                        now = time.perf_counter() - start
                        progress(live.read(snapshot, (now + last) / 2, round(1000 * first)))
                        next_sample = now + .20
        end = time.perf_counter() - start
        if not done or not usage or first is None or reason in ('error', 'cancelled', 'abort'):
            raise RuntimeError("输出不完整，请检查输入长度和引擎日志")
    finally:
        conn.close()
    finish = counters(port)
    n = usage['completion_tokens']
    rate = (n-1)/(end-first) if not internal and n > 1 and last > first else None
    ratio = None
    if live.exclusive and difference(start_metrics, finish, 'generation_tokens_total') == n:
        ratio = acceptance(start_metrics, finish)
    return dict(rate=round(rate, 2) if rate else None, ttft=round(1000 * first), accepted=ratio,
                tokens=n, prompt=usage["prompt_tokens"], time=time.time(), finish=reason)
