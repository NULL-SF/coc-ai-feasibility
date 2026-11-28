"""Measure 32/g8 and 64/g16 on real battles with one actor and four learners."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import statistics
import time

import torch

from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.entity_set_policy import EntitySetPolicy
from training.group_relative import group_advantages
from training.layout_tasks import task_from_record, training_case
from training.multigpu_grpo import MultiGPUGroupLearner
from training.process_rollout import ProcessRollouts
from training.spatial_draft import sample_plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = saved['config']
    catalog = json.loads(args.catalog.read_text())
    devices = cfg['training_devices']
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(17031)
    model = EntitySetPolicy(native_positions=cfg['native_positions'], layers=cfg['entity_layers'],
                            query_chunk=cfg['entity_query_chunk']).to(devices[0])
    learner = MultiGPUGroupLearner(model, devices=devices, include_draft=True,
        advantage_method='grpo', epochs=4, minibatch_episodes=32, entropy=cfg['entropy'],
        learning_rate=cfg['lr'], backbone_learning_rate=cfg['lr']/3,
        target_kl=None, adaptive_kl=False)
    learner.numeric_replay = True

    def reset(batch_size):
        model.load_state_dict(saved['model'])
        learner.optimizer.load_state_dict(deepcopy(saved['optimizer']))
        learner.version = saved['version']
        learner.minibatch_episodes = batch_size

    def synchronize():
        for device in devices:
            torch.cuda.synchronize(device)

    def task(item, seed):
        scenario, _ = task_from_record(item, seed)
        scenario.update(policy_entity_set_current=True, policy_entity_set_draft=True,
            policy_input_encoding='typed-entities-v1', policy_native_positions=cfg['native_positions'],
            policy_position_subdivisions=cfg['position_subdivisions'], policy_wait_ticks=cfg['wait_ticks'])
        return scenario, deepcopy(item['profile'])

    reports = []
    panels = [[training_case(catalog, saved['cursor']+4*p+i, seed=cfg['seed'])
               for i in range(4)] for p in range(2)]

    def trial(pool, panel, batch_size, seed, warmup=False):
        group_size = batch_size//4
        reset(batch_size)
        torch.manual_seed(seed)
        random.seed(seed)
        synchronize()
        before = pool.stats()
        began = time.perf_counter()
        tasks = [task(item, 200000+saved['cursor']+i) for i,item in enumerate(panel)
                 for _ in range(group_size)]
        draft_began = time.perf_counter()
        drafted = sample_plans(model.draft, tasks)
        draft_seconds = time.perf_counter()-draft_began
        rollout_began = time.perf_counter()
        futures = [pool.submit(s,p,plan,version=learner.version,
            layout_id=panel[i//group_size]['entry']['id'], label='batch-schedule-benchmark',
            reward_mode=cfg['reward_mode']) for i,((s,p),(plan,_)) in enumerate(zip(tasks,drafted))]
        sampled = [future.result(timeout=900) for future in futures]
        rollout_seconds = time.perf_counter()-rollout_began
        entries = []
        diagnostics = []
        for first in range(0,batch_size,group_size):
            advantages,diag = group_advantages([e['score'] for e,_ in sampled[first:first+group_size]])
            diagnostics.append(diag)
            for i,advantage in enumerate(advantages,first):
                episode, combat = sampled[i]
                assert episode['outcome']['ended'] and episode['rejected_commands']==0
                draft = drafted[i][1]
                if draft: draft[-1]['reward'] = episode['score']
                entries.append(dict(version=learner.version, draft=draft, combat=combat,
                    group_advantage=advantage, device_group=i//group_size))
        collection_seconds = time.perf_counter()-began
        after = pool.stats()
        synchronize()
        update_began = time.perf_counter()
        stats = learner.update(entries)
        synchronize()
        optimizer_seconds = time.perf_counter()-update_began
        assert stats['optimizer_steps']==4
        assert stats['initial_replay_max_abs_log_ratio']<1e-4
        row = dict(warmup=warmup, batch_size=batch_size, group_size=group_size,
            layout_ids=[item['entry']['id'] for item in panel],
            townhalls=[item['entry']['townhall'] for item in panel], seed=seed,
            draft_seconds=draft_seconds, rollout_seconds=rollout_seconds,
            collection_seconds=collection_seconds, optimizer_seconds=optimizer_seconds,
            total_seconds=collection_seconds+optimizer_seconds,
            sampler_battles_per_minute=60*batch_size/collection_seconds,
            total_battles_per_minute=60*batch_size/(collection_seconds+optimizer_seconds),
            seconds_per_optimizer_step=(collection_seconds+optimizer_seconds)/4,
            transitions=stats['transitions'], optimizer_steps=stats['optimizer_steps'],
            replay_error=stats['initial_replay_max_abs_log_ratio'],
            zero_variance_groups=sum(d['zero_variance'] for d in diagnostics),
            inference_seconds=after['inference_seconds']-before['inference_seconds'],
            mean_inference_batch=(after['inference_requests']-before['inference_requests'])/
                max(1,after['inference_batches']-before['inference_batches']))
        print(json.dumps(row),flush=True)
        if not warmup:reports.append(row)
        return row

    with HostBionicService() as service, HeadlessBattle(backend='host-bionic',
        host_service=service, policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
        with ProcessRollouts(model.combat,env,workers=32,max_batch=32,wait_seconds=.003,
            packed_observations=True,packed_trajectories=True) as pool:
            warmup=trial(pool,panels[0],32,17000,warmup=True)
            # Reverse the order for the second panel to reduce order/cache effects.
            for panel_index,order in enumerate(((32,64),(64,32))):
                for batch_size in order:
                    trial(pool,panels[panel_index],batch_size,18000+panel_index)
    summaries=[]
    for batch_size in (32,64):
        rows=[r for r in reports if r['batch_size']==batch_size]
        summaries.append(dict(batch_size=batch_size,group_size=batch_size//4,trials=len(rows),
            **{key:statistics.mean(r[key] for r in rows) for key in
               ('draft_seconds','rollout_seconds','collection_seconds','optimizer_seconds',
                'total_seconds','sampler_battles_per_minute','total_battles_per_minute',
                'seconds_per_optimizer_step')}))
    report=dict(checkpoint_version=saved['version'],workers=32,inference_devices=[devices[0]],
        training_devices=devices,epochs=4,warmup=warmup,trials=reports,summary=summaries,
        scope='Two four-layout panels; same frozen checkpoint and optimizer reset before each trial; real independent battles; production training stopped during timing.',
        limits='Different batch shapes can produce different sampled armies and trajectories despite equal initial seeds. Timings omit durable episode journal writes and validation.')
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'summary':summaries}),flush=True)


if __name__=='__main__':
    main()
