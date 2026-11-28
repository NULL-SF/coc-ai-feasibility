"""Fixed-army native trajectory fitting: representation versus policy learning.

All teacher trajectories come from TRAIN layouts. Validation layouts are never
used to choose teachers or optimize weights. This is a capability diagnosis,
not a deployment checkpoint or a claim of near-perfect strategy.
"""
import json,pickle,gzip,time,random,copy,os
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner
from training.recurrent_replay import recurrent_windows
from training.spatial_draft import sample_plan
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.diagnose_strategy_stages import ControlActor
OUT=Path('runs/strategy-diagnosis-20261119/real-layout-fit')
SOURCE=Path('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt')


def make_cases(model,catalog):
    cases=[]
    for th in (9,10,11,12):
        options=[r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th and sum(b['data']!=1000010 for b in r['scenario']['layout']['buildings'])>=60]
        item=sorted(options,key=lambda r:r['entry']['id'])[0]
        seed=220000+th;s,p=task_from_record(item,seed);torch.manual_seed(seed);plan,_=sample_plan(model.draft,s,p)
        heldout=max([r for r in catalog['eligible'] if r['split']=='validation' and r['entry']['townhall']==th],key=lambda r:sum(b['data']!=1000010 for b in r['scenario']['layout']['buildings']))
        hs,hp=task_from_record(heldout,seed)
        # Identical account levels and fixed army; only map differs.
        assert p==hp
        cases.append(dict(th=th,scenario=s,profile=p,plan=plan,train_id=item['entry']['id'],heldout_scenario=hs,heldout_id=heldout['entry']['id']))
    return cases


def collect(cases,model,stack):
    service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True))
    pools={mode:stack.enter_context(ProcessRollouts(ControlActor(model.combat,mode),env,workers=6,packed_observations=False,max_batch=32,wait_seconds=.003)) for mode in ('policy','random')}
    jobs=[]
    for case in cases:
        for mode in ('policy','random'):
            for repeat in range(8):
                seed=case['th']*10000+repeat
                rng=torch.Generator(device=model.device).manual_seed(seed).get_state()
                f=pools[mode].submit(case['scenario'],case['profile'],case['plan'],version=0,layout_id=case['train_id'],label='fit-teacher-search',inference_rng_state=rng)
                jobs.append((case,mode,repeat,f))
    records=[];selected=[]
    for case in cases:
        candidates=[]
        for c,mode,repeat,f in jobs:
            if c is not case:continue
            e,steps=f.result();record=dict(th=c['th'],layout_id=c['train_id'],mode=mode,repeat=repeat,**{k:e[k] for k in ('stars','damage','remaining','score','rejected_commands')});records.append(record)
            candidates.append((e,steps,record));print('search',json.dumps(record),flush=True)
        candidates.sort(key=lambda v:(v[0]['stars'],v[0]['damage'],v[0]['remaining'] if v[0]['stars']==3 else 0),reverse=True)
        # One best demonstrated native trajectory per map; no fabricated oracle.
        e,steps,record=candidates[0];selected.append(dict(case=case,episode=e,steps=steps,selection=record))
        (OUT/'search-results.json').write_text(json.dumps(records,indent=2))
    with (OUT/'teachers.pkl').open('wb') as f:pickle.dump(selected,f)
    return selected


def fit(selected,state,name,device,epochs=120):
    torch.set_num_threads(1);torch.manual_seed(17)
    model=SharedSpatialPolicy().to(device);model.load_state_dict(state['model'])
    if name=='frozen-backbone':
        for p in model.backbone.parameters():p.requires_grad_(False)
    # Draft head is irrelevant to the fixed-army probe and never optimized.
    for p in model.draft.parameters():p.requires_grad_(False)
    parameters=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.Adam(parameters,lr=1e-4)
    trajectories=[(r['steps'],[0.]*len(r['steps']),[0.]*len(r['steps'])) for r in selected]
    curve=[];initial=None
    for epoch in range(epochs+1):
        losses=[];total=sum(len(t[0]) for t in trajectories)
        optimizer.zero_grad(set_to_none=True)
        for window,lp,values,entropy in recurrent_windows(model.combat,trajectories,window_size=8):
            loss=-lp.sum()/total
            if epoch<epochs:loss.backward()
            losses.extend((-lp).detach().cpu().tolist())
        nll=float(np.mean(losses))
        if initial is None:initial=nll
        if epoch%10==0 or epoch==epochs:
            row=dict(epoch=epoch,teacher_action_nll=nll,relative_nll=nll/initial);curve.append(row)
            (OUT/(name+'-curve.json')).write_text(json.dumps(curve,indent=2));print(name,json.dumps(row),flush=True)
        if epoch==epochs:break
        torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step()
    torch.save(dict(model=model.cpu().state_dict(),name=name,epochs=epochs),OUT/(name+'.pt'))
    return curve


def evaluate(selected,state):
    results=[]
    with ExitStack() as stack:
        service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True))
        for name,path in [('initial',None),('frozen-backbone',OUT/'frozen-backbone.pt'),('full-backbone',OUT/'full-backbone.pt')]:
            model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(state['model'] if path is None else torch.load(path,map_location='cpu',weights_only=False)['model'])
            with ProcessRollouts(model.combat,env,workers=8,packed_observations=True,max_batch=32,wait_seconds=.003) as pool:
                jobs=[]
                for r in selected:
                    c=r['case']
                    for split in ('train','heldout'):
                        for repeat in range(4):
                            seed=c['th']*10000+100+repeat;rng=torch.Generator(device='cuda:0').manual_seed(seed).get_state()
                            f=pool.submit(c['scenario'] if split=='train' else c['heldout_scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'] if split=='train' else c['heldout_id'],label='fit-evaluation',inference_rng_state=rng)
                            jobs.append((c,split,repeat,f))
                for c,split,repeat,f in jobs:
                    e,_=f.result();row=dict(model=name,split=split,th=c['th'],repeat=repeat,**{k:e[k] for k in ('layout_id','stars','damage','remaining','score','rejected_commands')});results.append(row)
                    (OUT/'evaluation.json').write_text(json.dumps(results,indent=2));print('eval',json.dumps(row),flush=True)
    summary=[]
    for name in ('initial','frozen-backbone','full-backbone'):
        for split in ('train','heldout'):
            rr=[r for r in results if r['model']==name and r['split']==split]
            summary.append(dict(model=name,split=split,cases=len(rr),stars=float(np.mean([r['stars'] for r in rr])),damage=float(np.mean([r['damage'] for r in rr])),three_star_rate=float(np.mean([r['stars']==3 for r in rr]))))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    state=torch.load(SOURCE,map_location='cpu',weights_only=False);model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(state['model']);catalog=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text());cases=make_cases(model,catalog)
    (OUT/'protocol.json').write_text(json.dumps(dict(source=str(SOURCE),version=state['version'],cases=cases,teacher_search='8 policy + 8 random legal rollouts per TRAIN map; select best demonstrated native outcome',fit='Same actual combat head; behavior cloning terminal-selected trajectories; frozen versus full backbone; 120 passes',evaluation='4 fresh combat samples per map for original and both fitted policies; same input levels and army, 4 train maps and 4 disjoint validation maps',decision_rules=['NLL fits and native training outcomes improve: existing architecture can represent those demonstrated tactics; investigate exploration/credit assignment before resizing','Only unfrozen model improves: backbone adaptation matters; identify missing relational features before architecture change','NLL decreases without native outcome improvement: inspect compounding errors, multimodality and missing tactical state','Neither fits: audit action decoder and gradients before larger-network trials','Good train and poor heldout: focus invariance/relational generalization, not more fitting of the same maps'],limits='Best of 16 is a demonstrated lower bound on reachability, not an optimum. Probe weights are not promoted; no validation trajectories used as teachers.'),ensure_ascii=False,indent=2))
    with ExitStack() as stack:selected=collect(cases,model,stack)
    del model;torch.cuda.empty_cache()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(fit,selected,state,name,device) for name,device in [('frozen-backbone','cuda:2'),('full-backbone','cuda:3')]]
        for f in futures:f.result()
    evaluate(selected,state)
if __name__=='__main__':main()
