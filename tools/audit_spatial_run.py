"""Audit native frames, exact visible grid inputs, overlap conservation and PPO."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle.dataset import iter_episode_frames
from coc_battle.spatial import native_actions,CHANNELS,SIZE
import torch
from training.spatial_models import SpatialActorCritic


def main(directory):
    summary=json.loads((directory/'summary.json').read_text());assert summary['status']=='complete'
    manifest=json.loads((directory/'manifest.json').read_text())
    for name,digest in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    metrics=[json.loads(l) for l in (directory/'metrics.jsonl').read_text().splitlines()]
    episodes=[r for r in metrics if r['event']=='episode'];updates=[r for r in metrics if r['event']=='update']
    assert len(episodes)==summary['episodes'];assert all(r['parameter_delta_norm']>0 and r['gradient_norm']>0 and r['frozen_other_policy'] for r in updates)
    count=Counter();cells=set();overlaps=0;inputs=0;native_frames=0;active_wait=0
    for ep in episodes:
        p=Path(ep['journal_directory']);ep_manifest=json.loads((p/'manifest.json').read_text())
        assert ep_manifest['terminated'] and not ep_manifest['truncated']
        final=None;n=0
        for f in iter_episode_frames(p):assert f['step']==n;final=f;n+=1
        native_frames+=n;assert final['ended'] and final['destruction']==ep['damage']
        reward=sum(d['reward'] for af in p.glob('*.actions.json') for d in json.loads(af.read_text())['decisions'])
        assert abs(reward-ep['score'])<1e-6
        with gzip.open(p/'policy-inputs.jsonl.gz','rt') as stream:
            for line in stream:
                row=json.loads(line);o=row['observation'];grid=np.asarray(o['grid']);assert grid.shape==(len(CHANNELS),48,48) and np.isfinite(grid).all()
                assert len(o['global'])==24;assert all(len(e['features'])==36 for e in o['entities'])
                for r in o['resources']:
                    if r['spatial']:r['position_mask']=np.asarray(r['position_mask'],bool)
                actions=native_actions(o,row['action']);r=o['resources'][row['action']['resource']];count[r['kind']]+=1
                if r['spatial']:cells.add(row['action']['cell'])
                if r['kind']=='wait' and len(o['resources'])>1:active_wait+=1
                by_cell=Counter()
                for e in o['entities']:
                    if e['category']=='unit' and e['team']==0 and (e['hp'] is None or e['hp']>0):
                        x,y=e['position'];cx,cy=int(np.floor(x)),int(np.floor(y))
                        if 0<=cx<48 and 0<=cy<48:by_cell[(cy,cx)]+=1
                assert int(grid[7].sum())==sum(by_cell.values())
                overlaps+=sum(n>1 for n in by_cell.values());inputs+=1
    assert inputs==sum(e['decisions'] for e in episodes)
    drafts=0
    with gzip.open(directory/'draft-trajectories.jsonl.gz','rt') as stream:
        for line in stream:
            d=json.loads(line);steps=d['steps'];assert steps[-1]['terminated'] and all(not s['terminated'] for s in steps[:-1])
            assert abs(steps[-1]['reward']-sum(d['repeat_scores'])/len(d['repeat_scores']))<1e-6
            assert all('level' not in row for row in d['plan']['army']);drafts+=1
    state=torch.load(directory/'latest.pt',map_location='cpu',weights_only=False)
    head_deltas={}
    for key in ('draft','combat'):
        model=SpatialActorCritic();model.load_state_dict(state[key]);offset=0;delta=[]
        for name,parameter in model.named_parameters():
            n=parameter.numel()
            if name.startswith(('resource_head.','cell_query.','cell_bias.','count_head.')):
                delta.append(parameter.detach().reshape(-1)-state['initial'][key][offset:offset+n])
            offset+=n
        head_deltas[key]=float(torch.cat(delta).norm());assert head_deltas[key]>0
    starts=[r['stage'] for r in metrics if r['event']=='stage_start']
    assert starts==list(range(len(manifest['schedule'])))
    assert all((directory/f'checkpoint-stage-{i:03d}.pt').exists() for i in range(len(manifest['schedule'])+1))
    result=dict(policy_head_delta_norm=head_deltas,resume_stage_continuity=True,passed=True,episodes=len(episodes),native_frames=native_frames,exact_actor_inputs=inputs,
        updates=dict(Counter(r['phase'] for r in updates)),draft_trajectories=drafts,active_wait_decisions=active_wait,
        action_counts=dict(count),unique_deployment_cells=len(cells),overlapping_own_unit_cells=overlaps,
        all_overlap_counts_conserved=True,all_rewards_match_native_score=True,rejected_commands=sum(e['rejected_commands'] for e in episodes),
        source_hashes_match=True,checkpoint_reload_identical=summary['checkpoint_reload_identical'],device=summary['device'])
    (directory/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
