"""Explicit, reversible migration to permanent offense with a fresh evaluation baseline."""
import hashlib,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from coc_battle.entity_schema import registry_manifest
from training.entity_set_policy import EntitySetPolicy

AUDIT=ROOT/'runs/full-attack-coverage-20261122'
SOURCE=ROOT/'runs/entity-set-g8-b32-four-gpu-2x-fresh-20261122'
TARGET=ROOT/'runs/entity-set-permanent-offense-20261122'
POLICY='same-townhall-max-permanent-offense-v1'


def main():
    torch.set_num_threads(1)
    reports={}
    for name in ('native-report.json','pet-behavior-report.json','equipment-report.json','troops-spells-report.json','policy-smoke.json'):
        reports[name]=json.loads((AUDIT/name).read_text())
        assert reports[name]['passed'],name
    if (TARGET/'launch.json').exists():
        raise RuntimeError('Migration already launched; do not duplicate training')
    launch=json.loads((SOURCE/'launch.json').read_text());pid=launch['pid']
    command=Path(f'/proc/{pid}/cmdline').read_bytes()
    assert b'training.layout_exploration' in command and SOURCE.name.encode() in command
    env=dict(part.split('=',1) for part in Path(f'/proc/{pid}/environ').read_bytes().decode().split('\0') if '=' in part)
    before=json.loads((SOURCE/'status.json').read_text())
    # Verify shape and registry compatibility before touching the running process.
    probe=torch.load(SOURCE/'latest.pt',map_location='cpu',weights_only=False)
    assert probe['entity_set_protocol']['registry_sha256']==registry_manifest()['sha256']
    model=EntitySetPolicy(native_positions=True,layers=probe['config']['entity_layers'],query_chunk=2048)
    model.load_state_dict(probe['model']);del model,probe
    TARGET.mkdir(exist_ok=True,parents=True)
    (TARGET/'before-migration-status.json').write_text(json.dumps(before,indent=2))
    os.kill(pid,signal.SIGINT);deadline=time.monotonic()+50
    while Path(f'/proc/{pid}/stat').exists() and Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z':
        if time.monotonic()>deadline:raise RuntimeError('Shutdown timed out; no replacement launched')
        time.sleep(.25)
    shutil.copyfile(SOURCE/'latest.pt',TARGET/'migration-source.pt')
    state=torch.load(TARGET/'migration-source.pt',map_location='cpu',weights_only=False)
    config=json.loads((SOURCE/'config.launch.json').read_text())
    config.update(attack_policy=POLICY,evaluation_revision='permanent-offense-v1')
    (TARGET/'config.launch.json').write_text(json.dumps(config,indent=2))
    lineage=dict(source=str(SOURCE),source_version=state['version'],source_battles=state['battles'],
        source_attack_policy=state['attack_policy'],target_attack_policy=POLICY,
        source_checkpoint_sha256=hashlib.sha256((TARGET/'migration-source.pt').read_bytes()).hexdigest(),
        model_and_optimizer_preserved=True,rng_preserved=True,registry_unchanged=True,
        evaluation_history_reset=True,budget_updates=config['maximum_updates'],
        native_cases=sum(len(reports[k].get('results',[])) for k in ('native-report.json','equipment-report.json','troops-spells-report.json')),
        pet_behavior_cases=len(reports['pet-behavior-report.json']['cases']),timestamp=time.time())
    # This is an explicit action/task migration, not a claim that the source
    # checkpoint was trained with pets or all super troops. Keep it verbatim above.
    state['migration']=lineage;state['attack_policy']=POLICY
    state['config']=dict(state['config'],attack_policy=POLICY)
    state.update(history=[],training_progress=[],best=-float('inf'),best_rank=None,
                 progress_anchor=-float('inf'),patience=0,seen=[])
    torch.save(state,TARGET/'latest.pt');torch.save(state,TARGET/'initial.pt')
    (TARGET/'lineage.json').write_text(json.dumps(lineage,indent=2))
    catalog=AUDIT/'catalog-permanent.json'
    new_command=[str(ROOT/'.venv/bin/python'),'-u','-m','training.layout_exploration',
        '--config',str(TARGET/'config.launch.json'),'--catalog',str(catalog),
        '--output',str(TARGET),'--device','cuda:0','--resume']
    with (TARGET/'launcher.log').open('a') as log:
        child=subprocess.Popen(new_command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    new_launch=dict(pid=child.pid,command=new_command,detached_session=True,resumed_from_version=state['version'],
        source_run=str(SOURCE),coverage='all permanent attack content; calendar content excluded')
    (TARGET/'launch.json').write_text(json.dumps(new_launch,indent=2))
    if (SOURCE/'failure.json').exists():
        shutil.move(SOURCE/'failure.json',SOURCE/'permanent-migration-interrupt.json')
    (SOURCE/'superseded-by.json').write_text(json.dumps(dict(run=str(TARGET),pid=child.pid),indent=2))
    (SOURCE/'status.json').write_text(json.dumps(dict(state='superseded',updates=state['version'],next_run=str(TARGET)),indent=2))
    monitor_env=dict(env,COC_ENTITY_MONITOR_RUN=str(TARGET))
    with (TARGET/'monitor.log').open('a') as log:
        monitor=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-u','tools/monitor_entity_set_steps.py'],cwd=ROOT,
            stdout=log,stderr=subprocess.STDOUT,env=monitor_env,start_new_session=True)
    (TARGET/'monitor-launch.json').write_text(json.dumps(dict(pid=monitor.pid,detached_session=True),indent=2))
    (ROOT/'runs/current-entity-set-run.json').write_text(json.dumps(dict(run=str(TARGET),pid=child.pid),indent=2))
    print(json.dumps(dict(new_pid=child.pid,run=str(TARGET),source_version=state['version'],evaluation='new baseline before training')),flush=True)


if __name__=='__main__':main()
