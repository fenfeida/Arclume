"""Record one ordered, single-client B/B/A run. No prompts or answers in the output."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc.client import counters, difference
from benchmarks.replay import cases_for, request


def measure(port, stages, order, path):
    with path.open('x', encoding='utf8', newline='\n') as out:
        for stage, suite in enumerate(stages, 1):
            phase = f'{stage}{suite}'
            seconds = tokens = matched = count = 0
            for count, case in enumerate(cases_for(suite, order), 1):
                start = counters(port)
                r = request(case, suite, port)
                finish = counters(port)
                for key, metric in [('accepted', 'spec_decode_num_accepted_tokens_total'),
                                    ('proposed', 'spec_decode_num_draft_tokens_total'),
                                    ('generated', 'generation_tokens_total')]:
                    r[key] = difference(start, finish, metric)
                if r['generated'] is not None and r['generated'] != r['output_tokens']:
                    raise RuntimeError("Global counters disagree with usage. Check competing clients.")
                seconds += r['decode_s']
                tokens += r['timed_tokens']
                matched += r['windows_no_draft_match']
                out.write(json.dumps(dict(phase=phase, order=order, row=count, **r)) + '\n')
                out.flush()
            print(json.dumps(dict(phase=phase, requests=count, timed_tokens=tokens,
                                  seconds=seconds, tps=tokens/seconds, windows_matches=matched)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=18089)
    p.add_argument('--run', choices=['a', 'b', 'bba'], default='bba')
    p.add_argument('--order', choices=['linux', 'windows'], default='windows')
    p.add_argument('--out', type=Path, required=True, help='New JSONL file (refuses overwrite)')
    args = p.parse_args()
    measure(args.port, args.run, args.order, args.out)
