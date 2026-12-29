"""Recalculate public measurements offline. Run with --check to verify the saved report."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.replay import HERE, cases_for, long_report, report, summarize_ledger


def read(name):
    return json.loads((HERE / name).read_bytes())


def lines(name):
    return list(map(json.loads, (HERE / name).read_bytes().splitlines()))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def percentile(values, p):
    # Nearest-rank, including small samples. Avoid presenting a five-run p99.
    return sorted(values)[math.ceil(len(values)*p/100)-1]


def stats(rows):
    timed = [r for r in rows if r['timed_tokens'] > 0]
    rates = [r['timed_tokens']/r['decode_s'] for r in timed]
    first = [1000*r['ttft_s'] for r in rows]
    totals = {k: sum(r[k] for r in rows) for k in
              ('output_tokens', 'timed_tokens', 'decode_s', 'wall_s', 'accepted', 'proposed')}
    peak = timed[rates.index(max(rates))]
    values = dict(n=len(rows), timed=len(timed), **totals,
                  tps=totals['timed_tokens']/totals['decode_s'],
                  end_to_end=totals['output_tokens']/totals['wall_s'],
                  ttft_p50_ms=median(first), ttft_p95_ms=percentile(first, 95),
                  median_tps=median(rates), min_tps=min(rates), max_tps=max(rates),
                  peak_case=peak['kind'], acceptance_pct=100*totals['accepted']/totals['proposed'])
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in values.items()}


def standard():
    data = {}
    runs = []
    for n in ('01', '02'):
        rows = lines(f'native/windows-{n}.jsonl')
        check(len(rows) == 88, 'Expected B/B/A')
        for phase in ('1b', '2b', '3a'):
            group = [r for r in rows if r['phase'] == phase]
            for i, (row, task) in enumerate(zip(group, cases_for(phase[-1]), strict=True), 1):
                check(row['kind'] == task['kind'] and row['row'] == i and row['order'] == 'windows',
                      'Request order changed')
                check(row['generated'] == row['output_tokens'] and row['windows_no_draft_match']
                      and row['output_sha256'] == task['windows_no_draft_sha256'], 'Output mismatch')
                check(0 <= row['accepted'] <= row['proposed'] and
                      0 < row['ttft_s'] < row['wall_s'], 'Invalid counters or latency')
                if phase.endswith('b'):
                    check(row['timed_tokens'] == row['output_tokens'] == 512, 'Incomplete B')
                elif task['kind'] != 'math':
                    check(row['timed_tokens'] == row['output_tokens']-1 and
                          abs(row['wall_s'] - row['ttft_s'] - row['decode_s']) < 1e-5, 'A timing')
            data[n+'-'+phase] = stats(group)
        runs += rows
    for phase in ('1b', '2b', '3a'):
        data[phase] = stats([r for r in runs if r['phase'] == phase])
    hot = [r for r in runs if r['phase']=='2b']
    for kind in sorted({r['kind'].rsplit('-',1)[0] for r in hot}):
        data[kind] = stats([r for r in hot if r['kind'].rsplit('-',1)[0] == kind])
    return data


def agent():
    table = {}
    for cap in (1536, 4096):
        rows = lines(f'native/agent-{cap}.jsonl')
        check([(r['trial'], r['case']) for r in rows] ==
              [(n, k) for n in range(1, 6) for k in ('edit','write')], 'Missing coding tasks')
        for case in ('edit','write'):
            tasks = [r for r in rows if r['case']==case]
            replies = [r['code'] for r in tasks]
            for r in tasks:
                check(r['tool']['finish']=='tool_calls' and
                      all(x['cached']==0 and x['output']==x['generated'] and 0 < x['first_s'] < x['wall_s']
                          for x in (r['tool'], r['code'])), 'Tool or usage mismatch')
                check(case != 'edit' or r['expected_edit'], 'Edit mismatch')
                check(cap == 1536 or (r['syntax'] and r['code']['finish']=='stop'), 'Incomplete code')
            values = stats([dict(output_tokens=r['output'], timed_tokens=r['output']-1,
                                 decode_s=r['wall_s']-r['first_s'], wall_s=r['wall_s'],
                                 ttft_s=r['first_s'], accepted=r['accepted'], proposed=r['proposed'],
                                 kind=case) for r in replies])
            rates = [(r['output']-1)/(r['wall_s']-r['first_s']) for r in replies]
            values.update(sample_std_tps=round(stdev(rates), 4), mean_tps=round(mean(rates), 4),
                          mean_two_requests_s=round(mean(r['tool']['wall_s']+r['code']['wall_s']
                                                         for r in tasks), 5),
                          mean_accepted_per_draft=round(values['accepted']/sum(r['drafts'] for r in replies), 4),
                          parsed=sum(t['syntax'] for t in tasks),
                          stopped=sum(r['finish']=='stop' for r in replies))
            table[f'{case}-{cap}'] = values
    return table


def live():
    d = read('dsh-aggregate.json')
    peak = d['max_reply']
    hist = {int(k): v for k,v in d['one_second_windows']['histogram'].items()}
    return dict(completed=d['completed_replies'],
                overall_tps=round((d['output_tokens']-d['completed_replies'])*1000/d['first_delta_to_usage_ms'], 4),
                max_reply_tps=round((peak['output_tokens']-1)*1000/peak['first_delta_to_usage_ms'], 4),
                windows=sum(hist.values()), estimated_peak=max(hist),
                above_400=sum(n for k,n in hist.items() if k>400))


def calculate():
    raw = read('native/ledgers.json')
    lengths = {}
    for ctx in [32768, 65536, 131072, 262144]:
        pair = raw[str(ctx)]
        row = summarize_ledger(pair, ctx)
        row['input_over_ttft'] = round(sum(x['input'] for x in pair)/sum(x['first_s'] for x in pair), 3)
        lengths[str(ctx)] = row
    with (HERE/'native/prefill.csv').open(encoding='utf8') as f:
        spans = list(csv.DictReader(f))
    peak = max(spans, key=lambda r:int(r['tokens_per_s']))
    return dict(windows=standard(), coding=agent(), dsh=live(), long_context=lengths,
                prefill_interval=peak, historical=report(), historical_long=long_report())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = calculate()
    if args.check:
        check(read('summary.json') == result, 'Regenerate benchmarks/summary.json')
        print('OK: 176 standard requests, 20 two-turn coding tasks, 8 ledgers and DSH aggregates')
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
