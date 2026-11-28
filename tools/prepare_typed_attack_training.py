"""Prepare a new fixed-army run without importing any old model/optimizer state."""
from copy import deepcopy
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from coc_battle.entity_schema import SCHEMA, ENCODING, registry_manifest
from coc_battle.army_plan import validate_army_plan
from training.spatial_models import SharedSpatialPolicy

BASE=ROOT/'runs/attack-model-research-20261119-max/fixed-army-anchors'
NAME='hybrid-typed-superarcher-fresh-20261121'
STUDY_NAME='hybrid-typed-superarcher-study-20261121'


def prepare():
    run=BASE/NAME;study=BASE/STUDY_NAME
    if (run/'latest.pt').exists():raise RuntimeError('Never overwrite an existing training run')
    run.mkdir(exist_ok=True);study.mkdir(exist_ok=True)
    config=json.loads((BASE/'next-training-super-archer-blimp/config.json').read_text())
    old=json.loads((BASE/'hybrid-grpo-fresh-nokl-20261120/config.json').read_text())
    for key in ('initial_checkpoint','initial_optimizer','initialization','continue_from_run'):
        config.pop(key,None)
    config.update(input_encoding=ENCODING,attack_configuration_input=SCHEMA,
                  experiment='Fresh typed fixed-army encoder + hybrid; approved TH11 super-archer blimp army; no weight/optimizer reuse.')
    keys=('lr','batch_battles','repeats','minibatch_episodes','ppo_epochs','advantage','recurrent',
          'map_channels','residual_blocks','architecture','target_kl','adaptive_kl','wait_ticks',
          'native_positions','position_subdivisions','training_devices','evaluate_every','eval_repeats','greedy_every')
    differences={k:(old.get(k),config.get(k)) for k in keys if old.get(k)!=config.get(k)}
    if differences:raise ValueError('Unrequested hyperparameter differences: '+str(differences))
    validate_army_plan(config['fixed_attack']['plan'],config['fixed_attack']['profile'])
    torch.set_num_threads(1);torch.manual_seed(config['seed'])
    model=SharedSpatialPolicy(architecture='hybrid',map_channels=32,residual_blocks=2,
                             native_positions=True,input_encoding=ENCODING)
    (run/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    protocol=json.loads((BASE/'hybrid-grpo-fresh-nokl-study-20261120/protocol.json').read_text())
    protocol.update(state='preflight',arms=[dict(name=NAME,directory=str(run.relative_to(ROOT)),
                    architecture='hybrid',map_channels=32,residual_blocks=2,parameters=model.parameter_counts())],
                    initialization='Fresh seed17 weights and new optimizer; no checkpoint/optimizer/trajectory reuse.',
                    fixed_controls='New typed fixed-army input; TH11 EDrag + hound + super-archer/wizard blimp; original native battle and coordinates.',
                    comparison='New army/input run; old model retained only as history. No paired old/new accuracy claim.',
                    preflight='Typed fixed-army native/GRPO verification; see preflight.json.',
                    input_registry_hash=registry_manifest()['sha256'],input_encoding=ENCODING,
                    hyperparameter_comparison=dict(source='hybrid-grpo-fresh-nokl-20261120',checked=list(keys),differences=differences))
    protocol.pop('cpu_isolation_removed',None)
    (study/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (study/'input-registry.json').write_text(json.dumps(registry_manifest(),indent=2)+'\n')
    (study/'initialization-audit.json').write_text(json.dumps(dict(fresh=True,seed=config['seed'],
        initial_checkpoint=None,initial_optimizer=None,parameters=model.parameter_counts(),
        architecture='hybrid',input_encoding=ENCODING,hyperparameters_match=True),indent=2)+'\n')
    print(json.dumps(dict(run=str(run),study=str(study),parameters=model.parameter_counts())))


if __name__=='__main__':prepare()
