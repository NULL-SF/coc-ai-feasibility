"""One evidence-driven decoder intervention; unchanged simulator and backbone."""
import json,pickle,math,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import torch,numpy as np
from torch import nn
from training.spatial_models import SharedSpatialPolicy
from training.recurrent_replay import recurrent_windows
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.probe_real_layout_learning import OUT

class ContextualResourceScore(nn.Module):
    """Explicit state-candidate matching, added to the existing scalar score."""
    def __init__(self,base):
        super().__init__();self.base=base
        self.state=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128))
        self.candidate=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128))
        self.gate=nn.Parameter(torch.zeros(()))
    def forward(self,joint):
        return self.base(joint)+self.gate*(self.state(joint[...,:256])*self.candidate(joint[...,256:])).sum(-1,keepdim=True)/math.sqrt(128)

class Actor:
    def __init__(self,model):self.model=model;self.device=model.device;self.greedy=False
    def act_batch(self,observations,hiddens=None,*,generators=None,greedy=False):return self.model.act_batch(observations,hiddens,greedy=self.greedy,generators=generators)


def fit(name,device,selected,state):
    torch.set_num_threads(1)
    model=SharedSpatialPolicy().to(device);model.load_state_dict(state['model'])
    if name=='interaction':model.combat.resource_head=ContextualResourceScore(model.combat.resource_head).to(device)
    for p in model.draft.parameters():p.requires_grad_(False)
    # Same trainable backbone, combat head, LR, teachers and number of passes.
    params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.Adam(params,lr=1e-4)
    trajectories=[(r['steps'],[0.]*len(r['steps']),[0.]*len(r['steps'])) for r in selected];total=sum(len(t[0]) for t in trajectories);curve=[]
    for epoch in range(121):
        losses=[];opt.zero_grad(set_to_none=True)
        for window,lp,_,_ in recurrent_windows(model.combat,trajectories,window_size=8):
            if epoch<120:(-lp.sum()/total).backward()
            losses.extend((-lp).detach().cpu().tolist())
        if epoch%10==0:
            r=dict(epoch=epoch,nll=float(np.mean(losses)));curve.append(r);(OUT/('resource-'+name+'-curve.json')).write_text(json.dumps(curve,indent=2));print(name,json.dumps(r),flush=True)
        if epoch==120:break
        torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
    torch.save(dict(model=model.cpu().state_dict(),variant=name,extra_passes=120),OUT/('resource-'+name+'.pt'))


def evaluate(selected):
    rows=[]
    with ExitStack() as stack:
        service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));models={};pools={}
        for name in ('control','interaction'):
            m=SharedSpatialPolicy().to('cuda:0')
            if name=='interaction':m.combat.resource_head=ContextualResourceScore(m.combat.resource_head).to('cuda:0')
            m.load_state_dict(torch.load(OUT/('resource-'+name+'.pt'),map_location='cpu',weights_only=False)['model']);models[name]=Actor(m.combat)
            pools[name]=stack.enter_context(ProcessRollouts(models[name],env,workers=6,packed_observations=True,max_batch=32,wait_seconds=.003))
        for mode in ('sampled','greedy'):
            jobs=[]
            for name in models:
                models[name].greedy=mode=='greedy'
                for row in selected:
                    c=row['case']
                    for split in ('train','heldout'):
                        for repeat in range(4 if mode=='sampled' else 1):
                            rng=torch.Generator(device='cuda:0').manual_seed(c['th']*10000+100+repeat).get_state()
                            future=pools[name].submit(c['scenario'] if split=='train' else c['heldout_scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'] if split=='train' else c['heldout_id'],label='resource-head-intervention',inference_rng_state=rng)
                            jobs.append((name,c,split,repeat,future))
            for name,c,split,repeat,f in jobs:
                e,_=f.result();r=dict(variant=name,mode=mode,split=split,th=c['th'],repeat=repeat,**{k:e[k] for k in ('layout_id','stars','damage','remaining','score','rejected_commands')});rows.append(r);(OUT/'resource-intervention-evaluation.json').write_text(json.dumps(rows,indent=2));print('eval',json.dumps(r),flush=True)
    summary=[]
    for variant in ('control','interaction'):
        for mode in ('sampled','greedy'):
            for split in ('train','heldout'):
                rr=[r for r in rows if r['variant']==variant and r['mode']==mode and r['split']==split]
                summary.append(dict(variant=variant,mode=mode,split=split,cases=len(rr),stars=float(np.mean([r['stars'] for r in rr])),damage=float(np.mean([r['damage'] for r in rr])),three_star_rate=float(np.mean([r['stars']==3 for r in rr]))))
    (OUT/'resource-intervention-summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)


def main():
    torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));state=torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False)
    # Zero residual must preserve the common starting policy exactly.
    old=SharedSpatialPolicy();old.load_state_dict(state['model']);new=SharedSpatialPolicy();new.load_state_dict(state['model']);new.combat.resource_head=ContextualResourceScore(new.combat.resource_head)
    with torch.no_grad():
        for r in selected:
            obs=r['steps'][0]['observation'];a=old.combat.distributions(obs)[0].logits;b=new.combat.distributions(obs)[0].logits;torch.testing.assert_close(a,b,atol=0,rtol=0)
    (OUT/'resource-intervention-protocol.json').write_text(json.dumps(dict(hypothesis='Original decoder showed near-static candidate ranking across native combat states. Explicit multiplicative matching of current hidden state and candidate may improve context-sensitive resource decisions.',changed='Combat resource score only: existing MLP plus zero-initialized bilinear state-candidate residual; shared backbone and every other action head retained',controls='Identical 360-pass starting checkpoint; same four TRAIN teachers; same 120 additional passes, LR, optimizer, native simulator, fixed armies and evaluation seeds',initial_outputs_exactly_equal=True,decision='Keep only if native battle performance improves versus equally trained control, considering both train and heldout layouts; lower teacher NLL alone is insufficient',scope='Small capability probe, not final architecture selection; no production model promotion'),indent=2))
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs=[executor.submit(fit,name,device,selected,state) for name,device in [('control','cuda:2'),('interaction','cuda:3')]]
        for f in jobs:f.result()
    evaluate(selected)
if __name__=='__main__':main()
