"""Original CPU serial/multicore complete fixture replay throughput."""
import argparse,json,time,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record


def worker(worker_id,episodes,entry,scenario,stride):
    schedule={}
    for interval in entry['journal']:
        for command in interval['commands']:schedule.setdefault(int(interval['step']),[]).append({key:command[key] for key in ('kind','data','x','y','source','slot') if key in command})
    results=[]
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as cpu:
        for episode in range(episodes):
            start=time.perf_counter();cpu.reset(scenario,attack_options=entry['profile'],army_plan=entry['plan']);reset=time.perf_counter()-start
            actions_checked=0;observations=0
            while not cpu.frame['ended']:
                tick=cpu.frame['step']
                if tick>=16000:raise RuntimeError('Original battle did not terminate')
                next_action=min((step for step in schedule if step>tick),default=tick+stride)
                steps=min(stride,next_action-tick)
                result=cpu.advance(steps,actions=schedule.get(tick,[]),endpoint_only=True);observations+=1;actions_checked+=len(result['commands'])
            outcome=cpu.stepper.exports_sync.battle_outcome(hex(cpu.env.level),hex(cpu.env.mode))
            record=dict(worker=worker_id,episode=episode,ticks=cpu.frame['step'],elapsed_seconds=time.perf_counter()-start,reset_seconds=reset,observations=observations,commands_executed=actions_checked,outcome=outcome)
            results.append(record);print(json.dumps(record),flush=True)
    return results


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=1);p.add_argument('--episodes',type=int,default=4);p.add_argument('--case',type=int,default=0);p.add_argument('--observe-every',type=int,default=8);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if min(a.workers,a.episodes,a.observe_every)<=0 or a.observe_every>240:p.error('Invalid counts')
    entry=torch.load('runs/layout-exploration-20261116/feedforward-replay-native-fixture.pt',map_location='cpu',weights_only=False)['outcomes'][a.case]
    catalog=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text());record=next(row for row in catalog['eligible'] if row['entry']['id']==entry['layout_id']);scenario,_=task_from_record(record,94000)
    counts=[a.episodes//a.workers+(row<a.episodes%a.workers) for row in range(a.workers)];start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(worker,row,count,entry,scenario,a.observe_every) for row,count in enumerate(counts) if count]
        results=[record for job in jobs for record in job.result()]
    elapsed=time.perf_counter()-start
    report=dict(backend='original-cpu-host-bionic',workers=a.workers,completed_battles=len(results),elapsed_seconds=elapsed,battles_per_second=len(results)/elapsed,layout_id=entry['layout_id'],observe_every=a.observe_every,episodes=results,scope='Original CPU independent initialized episodes, same real-level profile/plan and fixed journal; includes resource setup, resets, complete ticks and historical endpoint observations with native checksum. Initial RNG differs by reset; not the exact-initial-state numeric parity suite. No model forward/encoding.')
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
