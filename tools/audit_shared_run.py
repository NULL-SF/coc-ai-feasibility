"""Audit shared native training, physical parameter sharing and frame journals."""
import gzip,hashlib,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle.dataset import iter_episode_frames
from coc_battle.spatial import native_actions,CHANNELS
from training.spatial_models import SharedSpatialPolicy


def audit(directory):
    summary=json.loads((directory/'summary.json').read_text());assert summary['status']=='clear_improvement'
    manifest=json.loads((directory/'manifest.json').read_text())
    for name,h in manifest['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    state=torch.load(directory/'successful.pt',map_location='cpu',weights_only=False)
    model=SharedSpatialPolicy();model.load_state_dict(state['model'])
    assert model.draft.backbone is model.combat.backbone
    assert not any('draft.backbone' in n or 'combat.backbone' in n for n in state['model'])
    params=[i for group in state['optimizer']['param_groups'] for i in group['params']];assert len(params)==len(set(params))
    changes={};offset=0;parts={'backbone':[],'draft':[],'combat':[]}
    for name,p in model.named_parameters():
        n=p.numel();diff=p.detach().reshape(-1)-state['initial'][offset:offset+n];offset+=n
        parts[name.split('.')[0]].append(diff)
    for name,p in parts.items():changes[name]=float(torch.cat(p).norm());assert changes[name]>0
    metrics=[json.loads(l) for l in (directory/'metrics.jsonl').read_text().splitlines()]
    episodes=[r for r in metrics if r['event']=='episode'];updates=[r for r in metrics if r['event']=='update']
    assert len(episodes)==summary['episodes']
    assert [r['version'] for r in updates]==list(range(1,summary['updates']+1))
    assert all(r['parameter_delta_norm']>0 and r['gradient_norm']>0 for r in updates)
    counts=Counter();frames=0;actor_inputs=0;overlap=0;cells=set();active_wait=0;forced=0
    for index,ep in enumerate(episodes):
        path=Path(ep['journal_directory']);m=json.loads((path/'manifest.json').read_text())
        assert m['complete'] and m['terminated'] and not m['truncated']
        rewards=0;active=0
        for f in sorted(path.glob('*.actions.json')):
            for d in json.loads(f.read_text())['decisions']:
                rewards+=d['reward'];active+=d.get('policy_decision',False)
                if not d.get('policy_decision',False):forced+=1
        assert abs(rewards-ep['score'])<1e-6
        with gzip.open(path/'policy-inputs.jsonl.gz','rt') as f:
            rows=[json.loads(l) for l in f]
        assert len(rows)==active==ep['decisions']
        for row in rows:
            o=row['observation'];grid=np.asarray(o['grid']);assert grid.shape==(len(CHANNELS),48,48) and np.isfinite(grid).all()
            for r in o['resources']:
                if r['spatial']:r['position_mask']=np.asarray(r['position_mask'],bool)
            native_actions(o,row['action']);r=o['resources'][row['action']['resource']]
            counts[r['kind']]+=1
            if r['spatial']:cells.add(row['action']['cell'])
            if r['kind']=='wait' and len(o['resources'])>1:active_wait+=1
            expected=Counter()
            for e in o['entities']:
                if e['category']=='unit' and e['team']==0 and (e['hp'] is None or e['hp']>0):
                    x,y=np.floor(e['position']).astype(int)
                    if 0<=x<48 and 0<=y<48:expected[y,x]+=1
            assert int(grid[7].sum())==sum(expected.values())
            overlap+=sum(v>1 for v in expected.values());actor_inputs+=1
        n=0;last=None
        for frame in iter_episode_frames(path):assert frame['step']==n;n+=1;last=frame
        assert last['ended'] and last['destruction']==ep['damage'] and n==ep['ticks']+1
        frames+=n
        if (index+1)%100==0:print('Audited native episodes',index+1,flush=True)
    result=dict(passed=True,episodes=len(episodes),updates=len(updates),one_physical_backbone=True,unique_optimizer_parameters=True,
        parameter_delta=changes,frames=frames,actor_inputs=actor_inputs,forced_wait_intervals_without_forward=forced,
        active_wait_decisions=active_wait,unique_deployment_cells=len(cells),overlapping_cells_conserved=overlap,
        action_counts=dict(counts),all_native_terminations=True,all_native_reward_sums_match=True,
        rejected_commands=sum(e['rejected_commands'] for e in episodes),source_hashes_match=True,
        before=summary['before'],after=summary['after'],test=summary['test'])
    (directory/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return result
if __name__=='__main__':audit(Path(sys.argv[1]))
