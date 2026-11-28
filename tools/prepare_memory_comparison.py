"""Fresh matched fixed-army GRU vs causal Transformer study."""
from pathlib import Path
from copy import deepcopy
import json,torch,os
from training.spatial_models import SharedSpatialPolicy
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
RUN_TAG=os.environ.get('COC_MEMORY_RUN_TAG','20261121')
STUDY=f'typed-memory-comparison-{RUN_TAG}'
def main():
    torch.set_num_threads(1)
    base=json.loads((ROOT/'hybrid-typed-superarcher-fresh-20261121/config.json').read_text())
    protocol=json.loads((ROOT/'hybrid-typed-superarcher-study-20261121/protocol.json').read_text())
    study=ROOT/STUDY;study.mkdir(exist_ok=True)
    arms=[];models=[]
    for label,memory,cpus,devices in [('gru','gru',list(range(8))+list(range(16,24)),['cuda:0','cuda:2']),('transformer','causal-transformer',list(range(8,16))+list(range(24,32)),['cuda:3','cuda:4'])]:
        name=f'typed-memory-{label}-fresh-{RUN_TAG}';directory=ROOT/name
        if (directory/'initial.pt').exists() or (directory/'latest.pt').exists():raise RuntimeError('Refusing to overwrite existing run')
        directory.mkdir(exist_ok=True);cfg=deepcopy(base)
        cfg.update(memory_architecture=memory,memory_context=128,training_devices=devices,
            experiment=f'Fresh memory comparison: {memory}; identical non-memory random initialization; no historical weights.')
        cfg['runtime_overrides'].update(rollout_workers=16,inference_max_batch=64)
        (directory/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        torch.manual_seed(cfg['seed'])
        model=SharedSpatialPolicy(architecture='hybrid',map_channels=32,residual_blocks=2,native_positions=True,input_encoding='typed-entities-v1',memory_architecture=memory,memory_context=128)
        models.append(model)
        arms.append(dict(name=name,directory=str(directory),architecture='hybrid',memory_architecture=memory,memory_context=128,training_cpus=cpus,training_devices=devices,parameters=model.parameter_counts()))
    a,b=[m.state_dict() for m in models]
    common=[k for k in a if not k.startswith('combat.memory.')]
    assert all(torch.equal(a[k],b[k]) for k in common)
    protocol.update(state='preflight',arms=arms,gpu_slots=['cuda:0','cuda:3'],parallel_runs=2,cpu_workers_per_run=16,
        initialization='Fresh seed17 models/optimizers; identical common random weights, independently initialized memory; no prior training reused.',
        comparison='Same typed input, hybrid and GRPO; only combat history module differs. Two-layer causal Transformer, width256, FF1024, 4heads, rotary positions, KV context128; GRU256. Same TBPTT16.',
        resources='All16 physical CPU cores split8+8;16workers each. GPUs0/2 vs3/4; no display reservation; GPU1 available for training work.',
        preflight='Both memory arms: original native rollout, replay/update/checkpoint tests and GPU gradient verification.',
        total_train_battles=2*base['batch_battles']*base['maximum_updates'],
        runtime_cpu_isolation=dict(display_cpus=[],training_cpus=list(range(32))),
        hyperparameter_comparison=dict(source='hybrid-typed-superarcher-fresh-20261121',unchanged=['batch_battles','repeats','minibatch_episodes','ppo_epochs','lr','target_kl','adaptive_kl','wait_ticks','fixed_attack','evaluate_every','eval_repeats','greedy_every','maximum_updates'],changed=['memory_architecture','memory_context','CPU workers/affinity','GPU assignment'],identical_common_parameter_tensors=len(common)))
    for key in protocol['hyperparameter_comparison']['unchanged']:
        assert all(json.loads((Path(arm['directory'])/'config.json').read_text())[key]==base[key] for arm in arms)
    (study/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for arm in arms:
        p=study/('preflight-'+arm['memory_architecture']);p.mkdir(exist_ok=True)
        q=deepcopy(protocol);q['arms']=[arm]
        # Preflight primary is cuda0; replicas use one card from each arm to check reduction.
        (p/'protocol.json').write_text(json.dumps(q,indent=2)+'\n')
    print(json.dumps(dict(study=STUDY,arms=arms,common_parameter_tensors=len(common)),indent=2))
if __name__=='__main__':main()
