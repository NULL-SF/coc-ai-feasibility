"""Summarize native command timing, keeping policy and forced idle separate."""
import gzip,json,statistics
from pathlib import Path
ROOT=Path('runs/attack-model-research-20261119-max')
def one(e):
 journal=e['journal'];commands=[(j['step']/62.5,c) for j in journal if not j.get('forced') for c in j.get('commands',[]) if c.get('result')==0];troops=[t for t,c in commands if c.get('kind') in ('troop','hero','siege','reinforcement')];spells=[t for t,c in commands if c.get('kind')=='spell'];abilities=[t for t,c in commands if c.get('kind')=='ability'];active=[j for j in journal if not j.get('forced')]
 return dict(version=e['version'],label=e['label'],th=e['profile']['townhall_level'],stars=e['stars'],decisions=e['decisions'],last_policy_seconds=max([j['step']/62.5 for j in active] or [0]),last_command_seconds=max([t for t,c in commands] or [0]),first_spell_seconds=min(spells) if spells else None,first_ability_seconds=min(abilities) if abilities else None,spell_before_any_unit=bool(spells and troops and min(spells)<min(troops)),abilities=len(abilities),wait_actions=e['action_counts'].get('wait',0))
def group(rr):
 if not rr:return None
 keys=['decisions','last_policy_seconds','last_command_seconds','first_spell_seconds','first_ability_seconds','wait_actions'];out=dict(cases=len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),spell_before_any_unit=sum(r['spell_before_any_unit'] for r in rr))
 for k in keys:
  vals=[r[k] for r in rr if r[k] is not None];out['median_'+k]=statistics.median(vals) if vals else None
 return out
def main():
 output=[]
 for name in ['direct','resource-warmstart','structured-resource','capacity-control']:
  rr=[]
  try:
   with gzip.open(ROOT/'max-ppo'/name/'episodes.jsonl.gz','rt') as f:
    for line in f:
     try:e=json.loads(line)
     except json.JSONDecodeError:continue
     rr.append(one(e))
  except EOFError:pass # Running gzip member may not have written its trailer yet.
  for label,subset in [('initial-validation',[r for r in rr if r['version']==0 and r['label']=='validation']),('recent-train',[r for r in rr if r['label']=='train'][-1024:])]:
   for difficulty in ['all','TH15-18']:
    ss=[r for r in subset if difficulty=='all' or r['th']>=15];output.append(dict(name=name,cohort=label,difficulty=difficulty,summary=group(ss)))
  if name=='direct':output.append(dict(name=name,cohort='validation-v28',difficulty='TH15-18',summary=group([r for r in rr if r['label']=='validation' and r['version']==28 and r['th']>=15])))
 p=ROOT/'ppo-action-timing-audit.json';p.write_text(json.dumps(dict(results=output,scope='Descriptive actual native command times, not a causal timing intervention.62.5native ticks/second. Forced compacted idle excluded from last policy decision. Running gzip snapshots may end at the last flushed complete episode.'),indent=2));print(json.dumps(output,indent=2))
if __name__=='__main__':main()
