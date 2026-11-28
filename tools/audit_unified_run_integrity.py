"""Read-only audit of saved full training trajectories and native outcomes."""
import gzip,json,math,sys,hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle.army_plan import validate_army_plan
from coc_battle.unified_actions import PROTOCOL,NATIVE_KINDS
from training.layout_tasks import permanent_attack_profile
@lru_cache(None)
def profile(th):return permanent_attack_profile(th)
def main():
 run=Path(json.loads((ROOT/'runs/current-unified-run.json').read_text())['run']);out=ROOT/'runs/unified-v2-full-review-20261122';out.mkdir(exist_ok=True)
 catalog=json.loads((ROOT/'runs/full-attack-coverage-20261122/catalog-permanent.json').read_text());lookup={r['entry']['id']:r for r in catalog['eligible']}
 metrics=[json.loads(l) for l in (run/'metrics.jsonl').read_text().splitlines() if l];versions=[m['version'] for m in metrics]
 assert versions==list(range(1,len(versions)+1)),versions
 for m in metrics:
  assert m['optimizer_steps']==4 and m['total_optimizer_steps']==m['version']*4,m
  assert m['initial_replay_error']<1e-3 and all(math.isfinite(m[k]) for k in ('gradient_norm','maximum_kl','mean_weighted_loss')),m
 counts=Counter();ops=Counter();townhalls=Counter();high=Counter();per_th={};max_siege=0;errors=[]
 for m in metrics:
  episodes=json.load(gzip.open(run/f"episodes-{m['version']-1}.json.gz",'rt'));assert len(episodes)==32
  for group in range(4):assert len({e['layout_id'] for e in episodes[group*8:(group+1)*8]})==1
  for e in episodes:
   counts['episodes']+=1;item=lookup[e['layout_id']];assert item['split']=='train';th=item['entry']['townhall'];townhalls[th]+=1
   validate_army_plan(e['plan'],profile(th))
   siege=sum(r['count'] for g in ('army','reinforcements') for r in e['plan'][g] if next(o for o in profile(th)[g] if o['type_id']==r['type_id']).get('siege'))
   max_siege=max(max_siege,siege);assert siege<=1,(e['layout_id'],e['plan'])
   assert e['version']==m['version']-1 and e['rejected_commands']==0
   o=e['outcome'];assert o['ended'] and o['source']=='native-stars-d87540-damage-1d0-timer-105c410'
   assert e['stars']==o['stars'] and e['damage']==o['destruction'] and 0<=e['stars']<=3 and 0<=e['damage']<=100
   assert abs(e['score']-(2*e['stars']+e['damage']/100))<1e-6
   assert e['stars']>=1 if e['damage']>=50 else True
   assert e['stars']==3 if e['damage']==100 else e['stars']<3
   journal=e['journal'];assert journal and journal[0]['step']==8 and journal[-1]['terminated']
   remaining={(g,r['type_id']):r['count'] for g in ('army','spells','heroes','reinforcements') for r in e['plan'][g]};deployed=set()
   for i,j in enumerate(journal):
    a=j['action'];assert a['protocol']==PROTOCOL;op=a['choices'][0]['value'];ops[op]+=1;counts['decisions']+=1
    assert 1<=j['ticks']<=2048
    if i:assert j['step']==journal[i-1]['step']+journal[i-1]['ticks']
    assert not j['terminated'] or i==len(journal)-1
    if op=='wait':assert j['submitted']==0 and not j['commands'] and j['ticks']<=a['quantity'];continue
    assert j['ticks']==1 and op in NATIVE_KINDS
    assert len(j['commands'])==j['submitted'] and all(c['result']==0 and c['clock']==j['step'] and c['kind'] in ((NATIVE_KINDS[op],'troop') if op=='deploy_siege' else (NATIVE_KINDS[op],)) for c in j['commands']),(m['version'],e['layout_id'],op,j)
    quantity=a['quantity'] if a['field_active']['quantity'] else 1
    assert quantity==j['submitted'];counts['commands']+=quantity
    fields={t['field']:t['value'] for t in a['choices']};ident=fields.get('resource');source=fields.get('source','army')
    if a['field_active']['position']:
     from coc_battle.v3_positions import raw_coordinates,LEGACY
     rx,ry=raw_coordinates(a['position'],a.get('position_encoding',LEGACY));xx=rx/512;yy=ry/512
     assert all(c['x']==xx and c['y']==yy for c in j['commands'] if 'x' in c)
    if op in ('deploy_troop','cast_spell','deploy_hero','deploy_siege'):
     group='reinforcements' if source=='donated' else 'heroes' if op=='deploy_hero' else 'spells' if op=='cast_spell' else 'army'
     key=(group,ident);assert key in remaining and remaining[key]>=quantity;(remaining.__setitem__(key,remaining[key]-quantity))
     if op=='deploy_hero':assert ident not in deployed;deployed.add(ident)
    elif op=='activate_hero_ability':assert ident in deployed
    if th>=14:high[op]+=1
   z=per_th.setdefault(th,dict(cases=0,stars=0,damage=0,three_stars=0));z['cases']+=1;z['stars']+=e['stars'];z['damage']+=e['damage'];z['three_stars']+=e['stars']==3
  if m['version']%16==0:print('audited batches',m['version'],flush=True)
 for th,z in per_th.items():
  z.update(mean_stars=z['stars']/z['cases'],mean_damage=z['damage']/z['cases'],three_star_rate=z['three_stars']/z['cases'])
 manifest=json.loads((run/'manifest.json').read_text());changed=[name for name,digest in manifest['sources'].items() if (ROOT/name).exists() and hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest]
 report=dict(passed=True,completed_batches=len(metrics),optimizer_steps=metrics[-1]['total_optimizer_steps'],counts=dict(counts),operations=dict(ops),townhalls=dict(townhalls),high_townhall_operations=dict(high),per_townhall=per_th,maximum_selected_siege=max_siege,max_replay_error=max(m['initial_replay_error'] for m in metrics),source_differences=changed)
 (out/'trajectory-integrity.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('per_townhall','operations','high_townhall_operations')}),flush=True)
if __name__=='__main__':main()
