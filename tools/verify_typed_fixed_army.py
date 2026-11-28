"""Inspectable catalog/input audit and isolated original-engine smoke verification."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from coc_battle import HeadlessBattle
from coc_battle.entity_schema import (SCHEMA, CATALOG_FIELDS, CATEGORY_FIELDS, REFERENCE_FIELDS,
                                     TABLES, definition, registry_manifest)
from coc_battle.spatial import SpatialObserver
from training.spatial_models import SharedSpatialPolicy
from training.observation_transport import inference_observation


def catalog_audit():
    from original_data_catalog import catalog
    tables={}
    for table in TABLES:
        records=catalog(table);unregistered={};unresolved=[];nonnumeric=[]
        for meta in records.values():
            for row in meta['rows']:
                for key,value in row.items():
                    if value and key not in CATALOG_FIELDS and key not in CATEGORY_FIELDS and key not in REFERENCE_FIELDS:
                        unregistered[key]=unregistered.get(key,0)+1
                    if value and key in CATALOG_FIELDS and value not in ('TRUE','FALSE'):
                        try:float(value)
                        except ValueError:nonnumeric.append(dict(type_id=meta['id'],field=key,value=value))
                for field,(target,_) in REFERENCE_FIELDS.items():
                    if row.get(field):
                        names={m['name'] for m in catalog(target).values()}
                        for name in row[field].split(';'):
                            if name.strip() and name.strip() not in names:
                                unresolved.append(dict(type_id=meta['id'],field=field,value=name.strip(),target=target))
        tables[table]=dict(records=len(records),type_levels=sum(len(m['rows']) for m in records.values()),
                           not_registered_fields=unregistered,unresolved_references=unresolved,
                           non_scalar_catalog_values=nonnumeric)
    return tables


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--native',action='store_true');parser.add_argument('--rollouts',action='store_true')
    parser.add_argument('--device',default='cpu');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(71)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    base=ROOT/'runs/attack-model-research-20261119-max/fixed-army-anchors'
    old=json.loads((ROOT/'visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json').read_text())
    new=json.loads((base/'next-training-super-archer-blimp/config.json').read_text())
    cases=[('old-edrag',old['scenario'],old['profile'],old['plan']),
           ('super-archer-blimp',json.loads((base/'next-training-super-archer-blimp/compiled-example.json').read_text()),
            new['fixed_attack']['profile'],new['fixed_attack']['plan'])]
    report=dict(schema=SCHEMA,registry=registry_manifest(),catalog=catalog_audit(),cases=[],
                scope='Fixed-army typed encoder; catalog availability is not native combat verification')
    (args.output/'registry.json').write_text(json.dumps(report['registry'],indent=2)+'\n')
    (args.output/'catalog-coverage.json').write_text(json.dumps(report['catalog'],indent=2)+'\n')
    model=SharedSpatialPolicy(architecture='hybrid',map_channels=32,residual_blocks=2,
                             native_positions=True,input_encoding='typed-entities-v1').to(args.device)
    report['parameters']=model.parameter_counts()
    def inspect(s,p,frame,native):
        observer=SpatialObserver(s,p);o=observer.build(frame,native)
        with torch.no_grad():
            a=model.backbone(o)[0];b=model.backbone(inference_observation(o))[0]
            error=(a-b).abs().max().item()
            torch.testing.assert_close(a,b,atol=1e-4,rtol=1e-4)
        return o,dict(entities=len(o['typed_entities']['entities']),resources=len(o['typed_entities']['resources']),
                      operations=len(o['typed_entities']['operations']),packed_max_error=error)
    for label,scenario,profile,plan in cases:
        print('INSPECT '+label,flush=True)
        s=deepcopy(scenario);s['policy_input_encoding']='typed-entities-v1'
        s.update(policy_native_positions=True,policy_position_subdivisions=2)
        if s.get('policy_native_positions'):s['policy_position_subdivisions']=2
        if args.native:
            from tools.host_bionic_service import HostBionicService
            with HostBionicService() as host:
                with HeadlessBattle(backend='host-bionic',host_service=host,policy_observer=True) as env:
                    env.reset(s,attack_options=profile,army_plan=plan)
                    before=bytes(env.stepper.exports_sync.snapshot(*env._args(),env.frame['step']))
                    o,result=inspect(env.initial_scenario,profile,env.frame,env.policy_state())
                    after=bytes(env.stepper.exports_sync.snapshot(*env._args(),env.frame['step']))
                    assert before==after;result['read_only_snapshot_identical']=True
                    # Native hero deployment validates instance binding after birth.
                    resource=next((i for i,r in enumerate(o['resources']) if r['kind']=='hero' and r['type_id']==28000002),None)
                    if resource is not None:
                        import numpy as np
                        from coc_battle.spatial import native_actions
                        action=dict(resource=resource,count_index=0,cell=int(np.flatnonzero(o['resources'][resource]['position_mask'])[0]))
                        if s.get('policy_native_positions'):action.update(offset_x=128,offset_y=128)
                        result_native=env.advance(8,native_actions(o,action))
                        assert all(c['result']==0 for c in result_native['commands'])
                        live,stats=inspect(env.initial_scenario,profile,env.frame,env.policy_state())
                        assert any(r['type_id']==28000002 for r in live['typed_entities']['entities'])
                        result['after_warden_deployment']=stats
        else:
            native=dict(observation_step=0,entities=[],deployment_mask=[1]*2500)
            if s.get('policy_native_positions'):native['deployment_mask_half']=[1]*10000
            o,result=inspect(s,profile,dict(step=0,clock=0,destruction=0,ended=False,inventory=[]),native)
        timings=[]
        with torch.no_grad():
            for _ in range(8):
                if args.device.startswith('cuda'):torch.cuda.synchronize()
                start=time.perf_counter();model.combat.act(o,greedy=True)
                if args.device.startswith('cuda'):torch.cuda.synchronize()
                timings.append(time.perf_counter()-start)
        result.update(label=label,acting_median_ms=statistics.median(timings[2:])*1000)
        report['cases'].append(result);print(json.dumps(result),flush=True)
    if args.rollouts:
        from tools.host_bionic_service import HostBionicService
        from training.layout_rollout import episode
        from training.shared_learner import SharedPPOLearner
        episodes=[];rollouts=[]
        with HostBionicService() as host:
            with HeadlessBattle(backend='host-bionic',host_service=host,policy_observer=True,reuse_runtime=True) as env:
                for label,scenario,profile,plan in cases:
                    for seed in (71,72):
                        torch.manual_seed(seed);s=deepcopy(scenario)
                        s['policy_input_encoding']='typed-entities-v1';s['policy_wait_ticks']=[8,240]
                        s.update(policy_native_positions=True,policy_position_subdivisions=2)
                        native_positions=bool(s.get('policy_native_positions',False))
                        if native_positions!=model.combat.native_positions:
                            # Fixtures here use the historical same coordinate action schema.
                            if native_positions:raise ValueError('Choose a native-position model for this fixture')
                        result,steps=episode(env,s,profile,plan,model.combat,version=0,layout_id=label,label='typed-smoke')
                        episodes.append(dict(version=0,draft=[],combat=steps,group=label,group_advantage=0.))
                        rollouts.append({k:result[k] for k in ('label','stars','damage','ticks','decisions','rejected_commands','wall_seconds','score')})
                        rollouts[-1]['style']=label;print(json.dumps(rollouts[-1]),flush=True)
                for i in range(0,len(episodes),2):
                    scores=[rollouts[i+j]['score'] for j in range(2)]
                    mean=sum(scores)/2;std=(sum((x-mean)**2 for x in scores)/2)**.5
                    for j in range(2):episodes[i+j]['group_advantage']=(scores[j]-mean)/max(std,1e-6)
                learner=SharedPPOLearner(model,advantage_method='grpo',epochs=1,minibatch_episodes=1,target_kl=None)
                report['update']=learner.update(episodes);report['rollouts']=rollouts
                path=args.output/'smoke.pt';torch.save(dict(model=model.state_dict(),optimizer=learner.optimizer.state_dict(),registry=registry_manifest()),path)
                state=torch.load(path,map_location=args.device,weights_only=False)
                model.load_state_dict(state['model']);learner.optimizer.load_state_dict(state['optimizer'])
                report['checkpoint_reload']=True
    report['passed']=True
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
