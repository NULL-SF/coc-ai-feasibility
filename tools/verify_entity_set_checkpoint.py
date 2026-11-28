"""Load a preflight checkpoint and exercise one synthetic resumed optimizer step."""
import argparse,json,time
from pathlib import Path
import torch
from coc_battle.spatial import SpatialObserver
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import DraftBuilder
from training.multigpu_grpo import MultiGPUGroupLearner


def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 torch.set_num_threads(1);saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False);cfg=saved['config']
 assert cfg['architecture']=='entity-set' and saved['version']>=1
 from coc_battle.entity_schema import registry_manifest
 expected=dict(policy='coc-entity-set-policy-v2',draft='coc-entity-set-draft-v2',battle='coc-entity-set-battle-v2',registry_sha256=registry_manifest()['sha256'])
 assert saved.get('entity_set_protocol')==expected
 model=EntitySetPolicy(native_positions=cfg['native_positions'],layers=cfg.get('entity_layers',2),query_chunk=cfg.get('entity_query_chunk',2048)).to('cuda:0')
 learner=MultiGPUGroupLearner(model,devices=cfg['training_devices'],include_draft=True,advantage_method='grpo',epochs=1,minibatch_episodes=4,entropy=0.)
 model.load_state_dict(saved['model']);learner.optimizer.load_state_dict(saved['optimizer']);learner.version=saved['version']
 assert len(learner.optimizer.state)>0
 example=json.loads(Path('visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json').read_text());scenario=example['scenario'];profile=example['profile']
 scenario.update(policy_input_encoding='typed-entities-v1',policy_entity_set_draft=True,policy_entity_set_current=True,
                 policy_native_positions=True,policy_position_subdivisions=2)
 draft=DraftBuilder(scenario,profile).observation()
 state=dict(observation_step=0,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000)
 battle=SpatialObserver(scenario,profile).build(dict(step=0,destruction=0,ended=False,inventory=[]),state)
 action_d,lp_d,_,_=model.draft.act(draft)
 import numpy as np
 i=next(i for i,r in enumerate(battle['resources']) if r['kind']=='troop')
 action_b=dict(resource=i,count_index=0,cell=int(np.flatnonzero(battle['resources'][i]['position_mask'])[0]),offset_x=128,offset_y=128)
 with torch.no_grad():lp_b=float(model.combat.evaluate_batch([battle],[action_b])[0][0])
 entry=dict(version=learner.version,group_advantage=1.,draft=[dict(observation=draft,action=action_d,log_prob=lp_d)],
            combat=[dict(observation=battle,action=action_b,log_prob=lp_b)])
 result=learner.update([entry]*4)
 assert result['initial_replay_max_abs_log_ratio']<1e-4 and learner.version==saved['version']+1
 assert result['parameter_deltas']['draft']>0 and result['parameter_deltas']['combat']>0
 report=dict(passed=True,source_checkpoint=str(args.checkpoint),checkpoint_version=saved['version'],
             updated_version=learner.version,optimizer_states=len(learner.optimizer.state),
             max_log_ratio=result['initial_replay_max_abs_log_ratio'],parameter_deltas=result['parameter_deltas'],
             scope='Load real preflight checkpoint then one synthetic update; original checkpoint is unchanged')
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
