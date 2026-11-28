"""Network-v3 integration/performance audit, independent from production runs."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from coc_battle.unified_draft import UnifiedDraft
from coc_battle.unified_actions import command,resolve
from coc_battle.v3_positions import ENCODING
from tools.host_bionic_service import HostBionicService
from tools.verify_unified_native import choose
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from training.unified_v3_policy import UnifiedV3Policy
from training.unified_learner import UnifiedGRPOLearner
from training.unified_transport import prepare,restore
from training.spatial_rollout import jsonable


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda:2');parser.add_argument('--output',default=str(ROOT/'runs/network-v3-audit-20261123'));args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(73)
    model=UnifiedV3Policy().to(args.device);report={'architecture':model.checkpoint_manifest(),'parameters':model.parameter_counts(),'checks':[]}
    def save(name,**values):
        report['checks'].append(dict(name=name,**values));(out/'integration.json').write_text(json.dumps(jsonable(report),indent=2)+'\n');print(name,values,flush=True)
    def sync():
        if model.device.type=='cuda':torch.cuda.synchronize(model.device)
    scenario,small_profile=make_task(budget=6)
    # Full TH18 draft, including catalog definitions, is not replaced by a small
    # synthetic tensor benchmark. No checkpoint/inference pointer is changed.
    obs=UnifiedDraft(scenario,permanent_attack_profile(18)).observation()
    sync();began=time.perf_counter()
    action,old,_,_=model.act(obs,generator=torch.Generator(device=model.device).manual_seed(73));sync()
    seconds=time.perf_counter()-began
    packed=restore(prepare(obs,{},wire=True),{})
    with torch.no_grad():actual=model.evaluate_batch([packed],[action])[0]
    error=abs(float(actual)-old);assert error<1e-3,error
    save('full_th18_draft',seconds=seconds,replay_error=error,layout=model.backbone.last_layout,
         peak_memory_bytes=torch.cuda.max_memory_allocated(model.device) if model.device.type=='cuda' else None)
    del obs,packed,actual
    # Native deployment uses real sampled x/y and original command execution.
    # The chosen OP is isolated for this command test, coordinates are unforced.
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        profile=permanent_attack_profile(18)
        battle=UnifiedBattle(env,scenario,profile,dict(army=[dict(type_id=4000000,count=8)],spells=[dict(type_id=26000053,count=2)]))
        observations=[];actions=[];records=[]
        for operation,fields in [('deploy_troop',{}),('cast_spell',{})]:
            if operation=='cast_spell':
                # Recall targeting must actually hit the previously deployed
                # troops; this targeting step tests native Recall, not strategy.
                units=[u for u in env.policy_state()['entities'] if u['data']==4000000 and u.get('team')==0]
                x=sum(u['x_raw'] for u in units)/len(units)/512;y=sum(u['y_raw'] for u in units)/len(units)/512
                o=battle.observation();old_action=choose(o,operation,resource=26000053,position=(x,y))
                legacy=command(o,old_action)[0];rx=round(legacy['x']*512);ry=round(legacy['y']*512)
                old_action.update(position_encoding=ENCODING,position=dict(cell=(ry//512)*50+rx//512,offset_x=rx%512,offset_y=ry%512))
                a=old_action
            else:
                o=battle.observation();o['legal_actions']=[a for a in o['legal_actions'] if a['choices'][0]['value']==operation]
                a,old,_,_=model.act(o,generator=torch.Generator(device=model.device).manual_seed(84))
                observations.append(o);actions.append(a);records.append(dict(observation=o,action=a,log_prob=old))
            resolve(o,a);r=battle.apply(o,a);assert all(c['result']==0 for c in r['commands']),r
            save('native_'+operation,action=a,result=r)
            if operation=='cast_spell':
                o=battle.observation();battle.apply(o,choose(o,'wait',quantity=100))
        groups=env.policy_state()['recalled_groups'];assert groups,groups
        o=battle.observation();o['legal_actions']=[a for a in o['legal_actions'] if a['choices'][0]['value']=='redeploy_recalled']
        a,old,_,_=model.act(o,generator=torch.Generator(device=model.device).manual_seed(85))
        before={u['id'] for g in groups for u in g['units']};r=battle.apply(o,a)
        assert all(c['result']==0 for c in r['commands']) and not env.policy_state()['recalled_groups'],r
        assert before <= {u['id'] for u in env.policy_state()['entities']}
        records.append(dict(observation=o,action=a,log_prob=old))
        save('native_recall_redeploy',action=a,result=r,group_members=len(before))
        # Real native observations, frozen sampled probabilities, actual Adam
        # step; two reward values exercise both signs of GRPO advantage.
        learner=UnifiedGRPOLearner(model,window=1,epochs=1,target_kl=None)
        episodes=[dict(layout_id='native-v3-smoke',version=0,score=score,steps=deepcopy(records)) for score in (0.,3.)]
        learner.normalize_groups(episodes,2)
        before=model.position_head.offset_x[-1].weight.detach().clone()
        stats=learner.update(episodes)
        assert stats['optimizer_steps']==1 and torch.isfinite(model.position_head.offset_x[-1].weight).all()
        # Symmetric duplicate trajectories cancel policy gradients; entropy
        # still updates parameters. This verifies mechanics, not reward learning.
        changed=float((before-model.position_head.offset_x[-1].weight).detach().abs().sum())
        assert changed>0,changed
        learner.save(out/'smoke.pt',run_manifest=dict(purpose='v3 implementation smoke; not a training result'))
        learner.load(out/'smoke.pt')
        save('native_observation_optimizer_and_checkpoint',stats=stats,parameter_delta=changed)
    report['passed']=True;(out/'integration.json').write_text(json.dumps(jsonable(report),indent=2)+'\n')

if __name__=='__main__':main()
