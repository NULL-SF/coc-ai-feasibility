"""Load existing entity weights and sample complete permanent attack plans on CPU."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from coc_battle import compile_army_plan
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import sample_plans

torch.set_num_threads(1)
source=ROOT/'runs/entity-set-g8-b32-four-gpu-2x-fresh-20261122/latest.pt'
state=torch.load(source,map_location='cpu',weights_only=False)
model=EntitySetPolicy(native_positions=True,layers=state['config']['entity_layers'],query_chunk=2048)
model.load_state_dict(state['model'])
scenario,_=make_task();scenario.update(policy_entity_set_draft=True,policy_native_positions=True,policy_position_subdivisions=2)
tasks=[(dict(scenario),permanent_attack_profile(th)) for th in (10,14,18)]
torch.manual_seed(217)
with torch.no_grad():
    results=sample_plans(model.draft,tasks,minimum_army_fraction=.99,minimum_spell_fraction=1.,require_heroes=True)
rows=[]
for (scenario,profile),(plan,steps) in zip(tasks,results):
    compile_army_plan(scenario,profile,plan)
    candidates=[s for s in steps if s['observation']['resources'][s['action']['resource']]['draft_group'] in ('pets','pet_skip','hero_mode','equipment')]
    selected=candidates[:4]+steps[-2:]
    with torch.no_grad():lp,_,_=model.draft.evaluate_batch([s['observation'] for s in selected],[s['action'] for s in selected])
    difference=max(abs(float(v)-s['log_prob']) for v,s in zip(lp,selected))
    assert difference<1e-4,difference
    rows.append(dict(townhall=profile['townhall_level'],draft_decisions=len(steps),pets=plan.get('pets',[]),heroes=len(plan['heroes']),replay_logprob_max_error=difference))
report=dict(passed=True,source_version=state['version'],model_shapes_unchanged=True,cases=rows)
(ROOT/'runs/full-attack-coverage-20261122/policy-smoke.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
