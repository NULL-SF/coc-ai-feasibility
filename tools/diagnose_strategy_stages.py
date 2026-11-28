"""Paired component interventions on original native battles, never training reward."""
import json,random,time,gzip,math
from pathlib import Path
from contextlib import ExitStack
from collections import defaultdict
import numpy as np
import torch
from coc_battle import HeadlessBattle
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan,DraftBuilder
from training.layout_tasks import task_from_record
from training.layout_exploration import random_full_plan
from training.process_rollout import ProcessRollouts
from tools.host_bionic_service import HostBionicService
from original_data_catalog import record
OUT=Path('runs/strategy-diagnosis-20261119')


def template_plan(scenario,profile):
    """Simple explicit mass-air / giant-support control, not an expert oracle."""
    builder=DraftBuilder(scenario,profile)
    air=any(r['type_id']==4000008 for r in profile['army'])
    main=4000008 if air else 4000003 if any(r['type_id']==4000003 for r in profile['army']) else 4000000
    for _ in range(sum(profile['capacities'].values())+20):
        o=builder.observation();rs=o['resources']
        def priority(r):
            g=r['draft_group'];ident=r['type_id']
            if g=='equipment':return (0,ident)
            if g=='heroes':return (1,ident)
            if g=='army':
                option=next(p for p in profile['army'] if p['type_id']==ident)
                if option['siege']:return (3,0 if ident==4000062 else 1,ident)
                selected_housing=builder.used['army_housing'];capacity=profile['capacities']['army_housing']
                if ident==main and (air or selected_housing<.4*capacity):return (2,0)
                return (4,0 if ident==(4000005 if air else 4000006) else 1 if ident==4000001 else 2,ident)
            if g=='spells':
                selected=builder.selected['spells']
                want=(26000002 if selected.get(26000002,0)<2 else 26000005) if air else (26000001 if selected.get(26000001,0)<2 else 26000002)
                return (5,0 if ident==want else 1 if ident==26000000 else 2,ident)
            return (10,ident)
        ri=min(range(len(rs)),key=lambda i:priority(rs[i]));r=rs[ri]
        # Spell balance and giant/support mix use individual selections.
        ci=0 if r['draft_group']=='spells' or (not air and main==4000003 and r['type_id']==main) else max(i for i,ok in enumerate(r['count_mask']) if ok)
        builder.apply(o,dict(resource=ri,count_index=ci))
        if builder.done:return builder.plan()
    raise RuntimeError('Template draft exceeded legal finite capacity')


class ControlActor:
    def __init__(self,model,mode):self.model=model;self.mode=mode;self.device=model.device
    def act_batch(self,observations,hiddens=None,*,generators=None,greedy=False):
        if self.mode=='policy':return self.model.act_batch(observations,hiddens,greedy=greedy,generators=generators)
        result=[]
        for i,o in enumerate(observations):
            generator=generators[i] if generators else None
            def pick(n):return int(torch.randint(n,(1,),device=self.device,generator=generator))
            resources=o['resources']
            if self.mode=='random':
                ri=pick(len(resources));r=resources[ri];counts=[j for j,v in enumerate(r['count_mask']) if v];ci=counts[pick(len(counts))]
                a=dict(resource=ri,count_index=ci)
                if r['spatial']:
                    cells=np.flatnonzero(r['position_mask']);a['cell']=int(cells[pick(len(cells))])
            else:
                step=o['global'][2]*180/.016;entities=o.get('entities',[])
                # Numeric transport is disabled for this public-input control.
                friendly=[e for e in entities if e['category']=='unit' and e['team']==0 and e.get('hp',0)>0]
                hurt={e['type_id'] for e in friendly if e.get('max_hp') and e['hp']/e['max_hp']<.55}
                def rank(r):
                    kind=r['kind']
                    if kind=='ability':return 0 if r['type_id'] in hurt or step>1000 else 8
                    return {'hero':1,'siege':2,'troop':3,'reinforcement':4,'spell':5,'unload':9,'wait':10}.get(kind,10)
                ri=min(range(len(resources)),key=lambda j:rank(resources[j]));r=resources[ri]
                if r['kind'] in ('ability','spell') and rank(r)>7:ri=0;r=resources[ri]
                # Pace buffs/defensive spells; wait remains a genuine control.
                if r['kind']=='spell' and (not friendly or step<180 or step%64>=8):ri=0;r=resources[ri]
                ci=max(j for j,v in enumerate(r['count_mask']) if v);a=dict(resource=ri,count_index=ci)
                if r['spatial']:
                    buildings=[e for e in entities if e['category']=='building' and e['type_id']!=1000010 and (e['hp'] is None or e['hp']>0)]
                    center=np.mean([e['position'] for e in buildings],axis=0) if buildings else np.array([24.,24.])
                    # Fixed west approach, locally spread along a short entry line.
                    if r['kind']=='spell':
                        name=record('spells',r['type_id'])['name']
                        if name in ('Healing','Rage','Haste','Invisibility','Clone') and friendly:center=np.mean([e['position'] for e in friendly],axis=0)
                        elif buildings:
                            if friendly:
                                fc=np.mean([e['position'] for e in friendly],axis=0);center=np.array(min(buildings,key=lambda e:np.linalg.norm(np.array(e['position'])-fc))['position'])
                            else:center=np.array(buildings[0]['position'])
                        target=center
                    else:
                        target=np.array([center[0]-12,center[1]+((int(step)//8)%5-2)*1.5])
                    ys,xs=np.nonzero(r['position_mask']);index=np.argmin((xs+.5-target[0])**2+(ys+.5-target[1])**2);a['cell']=int(ys[index]*r['position_mask'].shape[-1]+xs[index])
            result.append((a,0.,0.,None))
        return result


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1)
    checkpoint=Path('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(state['model'])
    catalog=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text());validation=[r for r in catalog['eligible'] if r['split']=='validation'];cases=[]
    for th in (4,6,8,9,10,11,12,13,14,15,16,17):
        group=[(i,r) for i,r in enumerate(validation) if r['entry']['townhall']==th]
        i,item=max(group,key=lambda ir:sum(b['data']!=1000010 for b in ir[1]['scenario']['layout']['buildings']))
        seed=71000+i;s,p=task_from_record(item,seed);torch.manual_seed(seed);random.seed(seed)
        learned,_=sample_plan(model.draft,s,p)
        plans=dict(policy=learned,template=template_plan(s,p),random=random_full_plan(s,p,random.Random(seed)))
        cases.append(dict(item=item,seed=seed,scenario=s,profile=p,plans=plans))
    arms=[('policy','policy'),('policy','random'),('template','policy'),('template','template'),('random','policy'),('random','random')]
    manifest=dict(checkpoint=str(checkpoint),version=state['version'],cases=[dict(id=c['item']['entry']['id'],th=c['profile']['townhall_level'],seed=c['seed'],plans=c['plans']) for c in cases],arms=arms,repeats=3,scope='12 unique validation layouts; most non-wall buildings per selected TH; account and plan held fixed across combat repeats',hypotheses=['Learned combat beats random combat under identical army','Template composition improves learned combat if army-selection quality is a bottleneck','Simple concentrated tactical control improves learned composition if deployment coherence is a bottleneck','Best of 3 measures demonstrated within-policy opportunity, not true achievable ceiling'],limits='Template is a simple control, not an expert oracle; repeated combat samples do not estimate generalization or prove architectural limits; test split untouched')
    (OUT/'paired-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    rows=[];began=time.monotonic()
    with ExitStack() as stack:
        service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True))
        pools={mode:stack.enter_context(ProcessRollouts(ControlActor(model.combat,mode),env,workers=6,packed_observations=False,max_batch=32,wait_seconds=.003)) for mode in ('policy','random','template')}
        jobs=[]
        for plan_mode,combat_mode in arms:
            for case in cases:
                for repeat in range(3):
                    seed=case['seed']+repeat*1000000
                    rng=torch.Generator(device='cuda:0').manual_seed(seed).get_state()
                    f=pools[combat_mode].submit(case['scenario'],case['profile'],case['plans'][plan_mode],version=state['version'],layout_id=case['item']['entry']['id'],label='diagnostic',inference_rng_state=rng)
                    jobs.append((plan_mode,combat_mode,case,repeat,f))
        with gzip.open(OUT/'paired-episodes.jsonl.gz','wt') as journal:
            for plan_mode,combat_mode,case,repeat,f in jobs:
                e,_=f.result();row=dict(plan_mode=plan_mode,combat_mode=combat_mode,repeat=repeat,th=case['profile']['townhall_level'],**{k:e[k] for k in ('layout_id','score','stars','damage','remaining','decisions','rejected_commands','population')});rows.append(row)
                journal.write(json.dumps(dict(**row,episode=e))+'\n');journal.flush()
                (OUT/'paired-progress.json').write_text(json.dumps(dict(completed=len(rows),total=len(jobs),elapsed_seconds=time.monotonic()-began,latest=row),indent=2));print(json.dumps(row),flush=True)
                (OUT/'paired-results.json').write_text(json.dumps(rows,indent=2))
    summary=[]
    for plan_mode,combat_mode in arms:
        rr=[r for r in rows if r['plan_mode']==plan_mode and r['combat_mode']==combat_mode]
        best=[max([r for r in rr if r['layout_id']==c['item']['entry']['id']],key=lambda r:(r['stars'],r['damage'],r['remaining'] if r['stars']==3 else 0)) for c in cases]
        summary.append(dict(plan=plan_mode,combat=combat_mode,cases=len(rr),mean_stars=float(np.mean([r['stars'] for r in rr])),mean_damage=float(np.mean([r['damage'] for r in rr])),three_star_rate=float(np.mean([r['stars']==3 for r in rr])),best_of_3_mean_stars=float(np.mean([r['stars'] for r in best])),layouts_with_any_three_star=sum(r['stars']==3 for r in best)))
    (OUT/'paired-summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
