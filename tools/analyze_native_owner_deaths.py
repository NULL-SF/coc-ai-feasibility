"""Summarize actual owner death mutations and direct dependency call coverage."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import time


def analyze(trace):
    owners={e['id']:e for e in trace['events'] if e['type']=='owner-death'}
    calls=defaultdict(list)
    for event in trace['events']:
        if event['type']=='owner-direct-call':
            assert event['parent'] in owners and 'result' in event
            calls[event['parent']].append(event)
    result=[]
    for fn in sorted({e['fn'] for e in owners.values()}):
        selected=[e for e in owners.values() if e['fn']==fn]
        changes={key:Counter() for key in ('owner','world','score','manager')}
        dependencies=Counter();sites=Counter();sequences=Counter()
        for e in selected:
            before=e['context_before'];after=e['context_after']
            for key in changes:
                a=e['before'] if key=='owner' else before[key]
                b=e['after'] if key=='owner' else after[key]
                assert len(a)==len(b)
                changes[key].update(i*4 for i,(x,y) in enumerate(zip(a,b)) if x!=y)
            child=calls[e['id']];dependencies.update(x['fn'] for x in child);sites.update(x['returnAddress'] for x in child)
            sequences[tuple(x['fn'] for x in child)]+=1
        result.append(dict(function=fn,calls=len(selected),direct_dependencies=dict(dependencies),direct_return_addresses=dict(sites),changed_raw_word_offsets={key:{hex(k):n for k,n in sorted(value.items())} for key,value in changes.items()},observed_direct_sequences=[dict(count=n,functions=list(seq)) for seq,n in sequences.most_common()]))
    return dict(timestamp=time.time(),passed=True,ticks=trace['ticks'],owner_calls=len(owners),unhooked_dependencies=trace.get('unhookedDependencies',[]),direct_calls=sum(map(len,calls.values())),functions=result,scope='Read-only original owner-death entry/exit raw owner/world/score/manager words and direct call-site-filtered dependencies. Virtual callees and nested effects not fully instrumented; this is porting evidence, not GPU execution or complete lifecycle coverage.')


def main():
    p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    with gzip.open(args.trace,'rt') as f:report=analyze(json.load(f))
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='functions'}))


if __name__=='__main__':main()
