"""Descriptive failure evidence from real trajectories, without engine changes."""
import gzip,json,math,statistics,hashlib,zlib
from collections import Counter,defaultdict
from pathlib import Path
from training.layout_tasks import attack_profile,ATTACK_POLICY,task_from_record
from full_configuration import choices
OUT=Path('runs/attack-model-research-20261119-max')
def main():
 OUT.mkdir(exist_ok=True);catalog_path=Path('runs/layout-exploration-20261116/catalog.json');catalog=json.loads(catalog_path.read_text());index={r['entry']['id']:r for r in catalog['eligible']};audits=[]
 for th in range(1,19):
  p=attack_profile(th);opts=choices(th)
  assert p==attack_profile(th,2000)
  for group in ('army','spells','heroes'):assert {r['type_id']:r['level'] for r in p[group]}=={r['data']:r['level'] for r in opts[group]}
  audits.append(dict(th=th,army_types=len(p['army']),spell_types=len(p['spells']),hero_types=len(p['heroes']),equipment_types=len(p['equipment']),castle_level=p['castle_level'],capacities=p['capacities'],catalog_excluded=opts.get('excluded',[])))
 # Write a new manifest, preserving historical reduced-level benchmark inputs.
 for item in catalog['eligible']:
  scenario,profile=task_from_record(item,0);assert scenario==item['scenario'];item['profile']=profile
 catalog['attack_policy']=ATTACK_POLICY;catalog['account_policy']='Matching TH maximum ordinary troop, spell, hero and equipment levels. No donated reinforcements; source defense unchanged.';catalog['derived_from']=str(catalog_path);catalog['derived_from_sha256']=hashlib.sha256(catalog_path.read_bytes()).hexdigest();(OUT/'catalog-max.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2))
 reports=[]
 for name in ['long-gru','reward-D-20261119','reward-D-full-validation-20261119']:
  path=Path('runs/layout-exploration-20261116')/name/'episodes.jsonl.gz'
  if not path.exists():continue
  ths=defaultdict(list);coverage=Counter();decisions=[];waits=[];elapsed_to_last=[];allrows=[]
  compressed=path.read_bytes();parts=[];complete=True
  while compressed:
   raw=zlib.decompressobj(16+zlib.MAX_WBITS);parts.append(raw.decompress(compressed));complete=complete and raw.eof;compressed=raw.unused_data
  content=b''.join(parts)
  for line in content.splitlines():
   try:e=json.loads(line)
   except json.JSONDecodeError:continue
   if e['label']!='train':continue
   allrows.append(e);th=e['profile']['townhall_level'];ths[th].append(e);coverage[e['layout_id']]+=1;decisions.append(e['decisions']);waits.append(e['action_counts']['wait']);clocks=[j['step'] for j in e['journal'] if not j.get('forced')]
   if clocks:elapsed_to_last.append((clocks[-1]-clocks[0])*.016)
  def composition(e):return tuple(sorted((r['type_id'],r['count']) for r in e['plan']['army']))
  strata=[]
  for th,ee in sorted(ths.items()):
   army=Counter(composition(e) for e in ee);dominant=Counter(max(e['plan']['army'],key=lambda r:r['count']*next(o['housing'] for o in e['profile']['army'] if o['type_id']==r['type_id']))['type_id'] for e in ee)
   strata.append(dict(th=th,episodes=len(ee),three_star_rate=sum(e['stars']==3 for e in ee)/len(ee),unique_armies=len(army),top_composition_fraction=army.most_common(1)[0][1]/len(ee),dominant_army_type_distribution=dict(dominant)))
  updates=[];metrics=path.with_name('metrics.jsonl')
  if metrics.exists():
   for l in metrics.open():
    e=json.loads(l)
    if e.get('event')=='update':updates.append(e)
  reports.append(dict(run=name,journal_gzip_footer_complete=complete,train_episodes=len(allrows),unique_train_layouts=len(coverage),episodes_per_map_min_median_max=[min(coverage.values()),statistics.median(coverage.values()),max(coverage.values())] if coverage else [],median_decisions=statistics.median(decisions) if decisions else None,median_selected_waits=statistics.median(waits) if waits else None,median_seconds_first_to_last_decision=statistics.median(elapsed_to_last) if elapsed_to_last else None,by_th=strata,last_optimizer_evidence={k:updates[-1].get(k) for k in ('version','epochs_attempted','initial_replay_max_abs_log_ratio','maximum_minibatch_kl','draft','combat')} if updates else None))
 output=dict(attack_policy=ATTACK_POLICY,profile_audit=audits,defense_preserved=True,historical_training=reports,interpretation_limits='These logs describe historical changing-policy training, not a controlled estimate of a capacity ceiling or an unbiased current-policy success rate. Planned idle tail is compacted; physical tick horizon alone does not equal the number of learned decisions.',coverage_gaps='Current benchmark account deliberately has no donated reinforcements. Public catalog excludes calendar events, super troop licences and donated spells. Maximum levels therefore describe currently supplied ordinary attack options, not complete real-game offensive resources.')
 (OUT/'learning-audit.json').write_text(json.dumps(output,ensure_ascii=False,indent=2));print(json.dumps({r['run']:{k:r[k] for k in ('train_episodes','unique_train_layouts','episodes_per_map_min_median_max','median_decisions','median_seconds_first_to_last_decision')} for r in reports},ensure_ascii=False))
if __name__=='__main__':main()
