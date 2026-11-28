"""Native-outcome entrance capability test, independent of the layout benchmark."""
import argparse,json,pickle,time
from pathlib import Path
import numpy as np
import torch
from coc_battle import HeadlessBattle
from coc_battle.spatial import SpatialObserver
from training.curriculum import make_task,army_from_choice
from tools.host_bionic_service import HostBionicService
from training.layout_rollout import terminal_score
from training.spatial_models import SharedSpatialPolicy

ROOT=Path('runs/architecture-understanding-20261119')

def generate(limit):
    rows=[];ROOT.mkdir(parents=True,exist_ok=True)
    with HostBionicService() as svc, HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
        for i in range(limit):
            orientation=i%4;shift=(i//4)%3-1;budget=(2,4,6)[(i//12)%3]
            scenario,profile=make_task(orientation=orientation,budget=budget)
            for b in scenario['layout']['buildings']:b['x']+=shift;b['y']+=(i//36)%2
            plan=army_from_choice(6,profile)
            # Four legal approaches outside the structures; labels are native results.
            cells=[(34+shift,24),(13+shift,24),(24+shift,13),(24+shift,34)]
            scores=[];outcomes=[];obs=None
            for x,y in cells:
                env.reset(scenario,attack_options=profile,army_plan=plan)
                current=SpatialObserver(env.initial_scenario,profile).build(env.frame,env.policy_state())
                ri=next(j for j,r in enumerate(current['resources']) if r['type_id']==4000000)
                assert current['resources'][ri]['position_mask'][y,x],(i,x,y)
                if obs is None:obs=current
                batch=env.advance(budget,[dict(kind='troop',data=4000000,x=x+.5,y=y+.5,offset=j) for j in range(budget)],endpoint_only=True)
                assert len(batch['commands'])==budget and all(c['result']==0 for c in batch['commands']),batch['commands']
                assert next(i['count'] for i in env.frame['inventory'] if i['data']==4000000)==0
                while not env.frame['ended']:
                    
                    if env.frame['step']>=16000:raise RuntimeError('Native battle exceeded tick budget')
                    env.advance(min(240,16000-env.frame['step']),[],endpoint_only=True)
                outcome=env.battle_outcome();scores.append(terminal_score(outcome));outcomes.append(outcome)
            row=dict(observation=obs,resource=ri,cells=[y*48+x for x,y in cells],scores=scores,outcomes=outcomes,orientation=orientation,shift=shift,budget=budget)
            rows.append(row)
            with (ROOT/'dataset.pkl').open('wb') as f:pickle.dump(rows,f)
            print(json.dumps(dict(case=i,scores=scores,spread=max(scores)-min(scores))),flush=True)
    (ROOT/'labels.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='observation'} for r in rows],indent=2))

def logits(model,rows):
    observations=[r['observation'] for r in rows]
    fused,maps=model.backbone.forward_batch(observations)
    values=[]
    for i,r in enumerate(rows):
        _,_,_,aux=model.combat.distributions(r['observation'],encoded=(fused[i:i+1],maps[i:i+1]))
        cell,_=model.combat.conditional(r['observation'],r['resource'],aux)
        values.append(cell.logits[torch.tensor(r['cells'],device=model.backbone.device)])
    return torch.stack(values)

def measure(model,rows):
    with torch.no_grad():
        z=logits(model,rows).cpu().numpy();scores=np.array([r['scores'] for r in rows]);pick=z.argmax(1)
        regret=scores.max(1)-scores[np.arange(len(rows)),pick]
    informative=scores.max(1)-scores.min(1)>.05
    return dict(tie_aware_accuracy=float((regret<1e-6).mean()),random_tie_aware_accuracy=float((scores>=scores.max(1,keepdims=True)-1e-6).mean()),mean_regret=float(regret.mean()),mean_score=float(scores[np.arange(len(rows)),pick].mean()),random_mean_score=float(scores.mean()),oracle_mean_score=float(scores.max(1).mean()),informative_cases=int(informative.sum()),informative_accuracy=float((regret[informative]<1e-6).mean()) if informative.any() else None)

def train(steps,device):
    torch.set_num_threads(1)
    with (ROOT/'dataset.pkl').open('rb') as f:rows=pickle.load(f)
    # Hold out translated geometry, keeping all four rotations in both partitions.
    train=[r for r in rows if r['shift']!=1];test=[r for r in rows if r['shift']==1]
    if not test:raise ValueError('Need at least 12 native cases')
    checkpoint=torch.load('runs/layout-exploration-20261116/long-gru/best.pt',map_location='cpu',weights_only=False)
    results={}
    for name in ('pretrained','frozen_pretrained','scratch'):
        torch.manual_seed(17);model=SharedSpatialPolicy().to(device)
        if name!='scratch':model.load_state_dict(checkpoint['model'])
        if name=='frozen_pretrained':
            for parameter in model.backbone.parameters():parameter.requires_grad_(False)
        initial=dict(train=measure(model,train),heldout=measure(model,test))
        optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);curve=[]
        for step in range(steps+1):
            if step%20==0 or step==steps:
                record=dict(step=step,train=measure(model,train),heldout=measure(model,test));curve.append(record);print(name,json.dumps(record),flush=True)
            if step==steps:break
            idx=np.random.default_rng(step).choice(len(train),min(12,len(train)),replace=False);batch=[train[j] for j in idx]
            z=logits(model,batch);scores=torch.tensor([r['scores'] for r in batch],device=device)
            # Equal weight for native-outcome ties; no arbitrary winning direction.
            target=(scores>=scores.max(1,keepdim=True).values-1e-6).float();target/=target.sum(1,keepdim=True)
            loss=-(target*torch.log_softmax(z,1)).sum(1).mean()
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        results[name]=dict(initial=initial,curve=curve)
        torch.save(model.state_dict(),ROOT/(name+'-entrance.pt'))
        (ROOT/'results.json').write_text(json.dumps(results,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,result in results.items():
        for split,style in [('train','-'),('heldout','--')]:
            xs=[r['step'] for r in result['curve']]
            axes[0].plot(xs,[r[split]['tie_aware_accuracy'] for r in result['curve']],style,label=f'{name}/{split}')
            axes[1].plot(xs,[r[split]['mean_regret'] for r in result['curve']],style,label=f'{name}/{split}')
    axes[0].set_ylabel('Native-best entrance accuracy (ties accepted)');axes[1].set_ylabel('Native score regret')
    for ax in axes:ax.set_xlabel('Supervised updates');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'curves.png',dpi=160)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',type=int,default=0);p.add_argument('--steps',type=int,default=200);p.add_argument('--device',default='cuda:2');a=p.parse_args()
    if a.generate:generate(a.generate)
    else:train(a.steps,a.device)
