"""A two-turn coding harness. Read one fixed fixture, then edit it or write new code.
No files are read on model instructions. Never execute a generated answer.
"""
import argparse
import ast
import hashlib
import http.client
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc.client import counters, difference

MODULE = r'''"""Read and validate inventory snapshots."""
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Item:
    sku: str
    warehouse: str
    quantity: int
    reserved: int

    def free(self) -> int:
        return self.quantity - self.reserved


def parse_line(line: str) -> Item:
    fields = [value.strip() for value in line.split(",")]
    if len(fields) != 4:
        raise ValueError("expected four fields")
    sku, warehouse, quantity, reserved = fields
    if not sku or not warehouse:
        raise ValueError("empty identifier")
    item = Item(sku, warehouse, int(quantity), int(reserved))
    if item.quantity < 0 or item.reserved < 0:
        raise ValueError("negative stock")
    return item


def read_items(lines: Iterable[str]) -> list[Item]:
    items = []
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            items.append(parse_line(line))
        except ValueError as error:
            raise ValueError(f"invalid snapshot row {number}") from error
    return items


def needs_restock(items: Iterable[Item], threshold: int) -> list[str]:
    # Return SKUs whose total free stock is strictly below the threshold.
    totals = {}
    for item in items:
        totals[item.sku] = totals.get(item.sku, 0) + item.free()
    return sorted(sku for sku, total in totals.items() if total <= threshold)


def format_report(items: Iterable[Item]) -> str:
    lines = ["sku,warehouse,free"]
    for item in sorted(items, key=lambda row: (row.sku, row.warehouse)):
        lines.append(f"{item.sku},{item.warehouse},{item.free()}")
    return "\n".join(lines) + "\n"
'''
CASES = {
    'edit': 'Fix the boundary bug in needs_restock. Only replace the incorrect comparison '
            'operator. Preserve everything else. Return the entire corrected module.',
    'write': 'Write a new test_inventory.py using unittest. Cover valid and invalid rows, '
             'comments, duplicate SKUs across warehouses, negative inventory, strict restock '
             'boundaries and report ordering. Import from inventory. Return only this test module.'
}
TOOL = {"type": "function", "function": {
    "name": "read_file", "description": "Read inventory.py from the fixture.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string",
                   "enum": ["inventory.py"]}}, "required": ["path"], "additionalProperties": False}}}


def inspect_code(case, answer):
    code = answer.strip()
    if code.startswith(('~~~', chr(96) * 3)) and code.endswith(('~~~', chr(96) * 3)):
        code = code.split('\n', 1)[-1][:-3].strip()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return dict(syntax=False, expected_edit=None if case == 'write' else False)
    ok = None
    if case == 'edit':
        expected = MODULE.replace('total <= threshold', 'total < threshold')
        ok = ast.dump(tree) == ast.dump(ast.parse(expected))
    return dict(syntax=bool(tree.body), expected_edit=ok)


def chat(port, messages, tool, limit):
    payload = dict(model='qwen4-35b-a3b', messages=messages, tools=[TOOL],
                   tool_choice='required' if tool else 'none', seed=42,
                   stream=True, stream_options={'include_usage': True},
                   temperature=0, max_tokens=128 if tool else limit,
                   chat_template_kwargs={'enable_thinking': False})
    body = json.dumps(payload).encode()
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=180)
    before = counters(port)
    first = usage = reason = None
    done = False
    chunks, name, call_id, params = [], '', '', ''
    try:
        start = perf_counter()
        c.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        response = c.getresponse()
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {response.read(220)!r}')
        for line in response:
            if not line.startswith(b'data:'):
                continue
            value = line[5:].strip()
            if value == b'[DONE]':
                done = True
                break
            event = json.loads(value)
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                reason = choice.get('finish_reason') or reason
                delta = choice.get('delta', {})
                if delta.get('content'):
                    chunks.append(delta['content'])
                    if first is None:
                        first = perf_counter()
                for part in delta.get('tool_calls', []):
                    if part.get('index', 0) != 0:
                        raise ValueError('More than one tool requested')
                    if first is None:
                        first = perf_counter()
                    call_id = part.get('id') or call_id
                    fn = part.get('function', {})
                    name += fn.get('name') or ''
                    params += fn.get('arguments') or ''
        end = perf_counter()
    finally:
        c.close()
    after = counters(port)
    if not done or not first or not usage or not reason:
        raise RuntimeError('Incomplete response')
    n = usage['completion_tokens']
    row = dict(input=usage['prompt_tokens'], output=n, first_s=first-start, wall_s=end-start,
               finish=reason, cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'))
    for key, metric in [('accepted', 'spec_decode_num_accepted_tokens_total'),
                        ('proposed', 'spec_decode_num_draft_tokens_total'),
                        ('drafts', 'spec_decode_num_drafts_total'),
                        ('generated', 'generation_tokens_total')]:
        row[key] = difference(before, after, metric)
    if row['generated'] not in (None, n):
        raise RuntimeError('Usage mismatch, check for other clients')
    text = ''.join(chunks)
    if tool:
        if name != 'read_file' or not call_id or json.loads(params) != {'path': 'inventory.py'}:
            raise ValueError('Unexpected tool or arguments')
        call = dict(type='function', id=call_id, function=dict(name=name, arguments=params))
        messages.extend([dict(role='assistant', content=text, tool_calls=[call]),
                         dict(role='tool', tool_call_id=call_id, content=MODULE)])
    else:
        if name or not text or n < 2:
            raise ValueError('Expected a code response')
        row['sha256'] = hashlib.sha256(text.encode()).hexdigest()
    return row, text


def measure(port, repeat, path, limit):
    with path.open('x', encoding='utf8', newline='\n') as stream:
        for trial in range(1, repeat + 1):
            for case, prompt in CASES.items():
                messages = [dict(role='user', content='First call read_file on inventory.py. '
                                 + prompt + ' Output raw Python without markdown or explanations.')]
                tool, _ = chat(port, messages, True, limit)
                result, answer = chat(port, messages, False, limit)
                record = dict(trial=trial, case=case, tool=tool, code=result, **inspect_code(case, answer))
                stream.write(json.dumps(record) + '\n')
                stream.flush()
                print(trial, case, result['output'], result['finish'], record['syntax'],
                      record['expected_edit'], round((result['output']-1)/(result['wall_s']-result['first_s']), 2),
                      flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=18089)
    p.add_argument('--repeat', type=int, default=5)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--max-tokens', type=int, choices=[1536, 4096, 8192], default=4096)
    args = p.parse_args()
    if not 1 <= args.repeat <= 100:
        p.error('repeat must be in 1..100')
    measure(args.port, args.repeat, args.out, args.max_tokens)
