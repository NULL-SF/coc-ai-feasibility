"""Own the two-seed five-GPU study through convergence and publish comparisons."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False


def launch(root,name,gpu,resume=False):
    d=root/name
    config=json.loads((d/'config.json').read_text())
    if config.get('continue_from_run') and not (d/'latest.pt').exists():
        from fork_layout_run import initialize
        initialize(d);resume=True
    args=[sys.executable,'-m','training.layout_exploration','--config',str(d/'config.json'),
        '--catalog',str(root/'catalog.json'),'--output',str(d),'--device',f'cuda:{gpu}' if gpu is not None else 'cpu']
    if resume:
        args.append('--resume')
        if (d/'status.json').exists():
            status=json.loads((d/'status.json').read_text());status['state']='resuming';write(d/'status.json',status)
    with (d/'stdout.log').open('ab') as log:
        p=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    if (root/'batched-encoder-audit.json').exists():
        write(d/'batched-encoder-upgrade.json',dict(pid=p.pid,state='loaded_on_launch',audit=str(root/'batched-encoder-audit.json')))
    settings_path=root/'runtime-settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text()).get('rollout_workers',1)>1:
        write(d/'parallel-rollout-upgrade.json',dict(pid=p.pid,state='loaded_on_launch',runtime_settings=json.loads(settings_path.read_text()),runtime_fingerprint=hashlib.sha256(settings_path.read_bytes()).hexdigest()))
    return dict(run=name,gpu=gpu,pid=p.pid)


def summarize(root,complete=False):
    try:from .current_best_policy import validation_rank
    except ImportError:from current_best_policy import validation_rank
    groups=defaultdict(list)
    for d in root.glob('*/'):
        if not (d/'summary.json').exists():continue
        s=json.loads((d/'summary.json').read_text());groups[d.name.split('-seed')[0]].append(dict(run=d.name,**s))
    comparisons=[]
    for variant,results in groups.items():
        n=len(results)
        comparisons.append(dict(variant=variant,seeds=n,parameters=json.loads((root/results[0]['run']/'manifest.json').read_text())['parameters']['total'],
            mean_full_validation_score=sum(r['full_validation']['mean_score'] for r in results)/n,
            mean_full_validation_stars=sum(r['full_validation']['mean_stars'] for r in results)/n,
            mean_full_validation_damage=sum(r['full_validation']['mean_damage'] for r in results)/n,
            mean_test_score=sum(r['test']['mean_score'] for r in results)/n,
            mean_initial_test_score=sum(r['initial_test']['mean_score'] for r in results)/n,
            mean_test_stars=sum(r['test']['mean_stars'] for r in results)/n,
            mean_test_damage=sum(r['test']['mean_damage'] for r in results)/n,
            mean_test_three_star_rate=sum(r['test']['three_star_rate'] for r in results)/n,
            total_battles=sum(r['battles'] for r in results),runs=[r['run'] for r in results]))
    comparisons.sort(key=lambda x:(x['mean_full_validation_stars'],x['mean_full_validation_damage'],x['mean_full_validation_score']),reverse=True)
    catalog=json.loads((root/'catalog.json').read_text())
    source_changed=[p for p,h in catalog['source_hashes'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    result=dict(state='complete' if complete else 'running',selection_metric='full validation stars, destruction, then three-star time; never test',
        comparisons=comparisons,winner=comparisons[0]['variant'] if complete and comparisons else None,
        source_files_changed=source_changed,dataset=catalog['summary'])
    plan=json.loads((root/'study-plan.json').read_text())
    architecture=[]
    for name in plan.get('architecture_candidates',[]):
        path=root/name/'summary.json'
        if path.exists():
            summary=json.loads(path.read_text())
            architecture.append(dict(run=name,full_validation_score=summary['full_validation']['mean_score'],full_validation=summary['full_validation'],test_report=summary['test']))
    result['architecture_comparisons']=sorted(architecture,key=lambda r:validation_rank(r['full_validation']),reverse=True)
    result['architecture_screening_complete']=bool(plan.get('architecture_candidates')) and len(architecture)==len(plan['architecture_candidates'])
    extended=[]
    for name in plan.get('long_training_candidates',[]):
        path=root/name/'summary.json'
        if path.exists():
            summary=json.loads(path.read_text())
            extended.append(dict(run=name,full_validation_score=summary['full_validation']['mean_score'],full_validation=summary['full_validation'],test_report=summary['test']))
    result['extended_architecture_comparisons']=sorted(extended,key=lambda r:validation_rank(r['full_validation']),reverse=True)
    if plan.get('selection_run_names'):
        eligible=[]
        for name in plan['selection_run_names']:
            path=root/name/'summary.json'
            if path.exists():eligible.append((validation_rank(json.loads(path.read_text())['full_validation']),name))
        result['selection_metric']=plan['selection']
        result['winner']=max(eligible)[1] if complete and eligible else None
    try:from .current_best_policy import publish
    except ImportError:from current_best_policy import publish
    result['current_best_checkpoint']=publish(root)
    write(root/'study-results.json',result)
    if complete:
        table=''.join(f"<tr><td>{r['variant']}</td><td>{r['seeds']}</td><td>{r['parameters']/1000000:.2f}M</td><td>{r['mean_full_validation_stars']:.3f}</td><td>{r['mean_full_validation_damage']:.2f}%</td><td>{r['mean_full_validation_score']:.3f}</td><td>{r['mean_test_stars']:.3f}</td><td>{r['mean_test_damage']:.2f}%</td><td>{100*r['mean_test_three_star_rate']:.1f}%</td></tr>" for r in comparisons)
        best=result['current_best_checkpoint'];validation=best['full_validation'];counts=catalog['summary']['splits']
        (root/'results.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>共享骨干训练实验结果</title>
<style>body{{font:16px system-ui;margin:30px;color:#18324a}}td,th{{padding:12px;border-bottom:1px solid #ccc}}img{{width:100%}}</style>
<h1>混合原始阵型 · 架构与训练配置比较</h1><p>各组达到配置的验证平台期且完整遍历训练布局后停止。最优方法按完整验证集的平均星数、摧毁率、三星剩余时间依次选择，测试集仅用于最终报告。</p>
<p>当前探索范围内最优检查点：{result['winner']}。完整验证集平均 {validation['mean_stars']:.3f} 星、摧毁率 {validation['mean_damage']:.2f}%。</p>
<p>阵型 {catalog['summary']['eligible']} 个：训练 {counts['train']}、验证 {counts['validation']}、独立测试 {counts['test']}；同布局族不跨集合。评估使用固定逐案例种子的采样策略。进攻档案采用同本、等级差 0/1/2 按 6/3/1 采样，未配置己方援军；防守数据保持原级。</p>
<p><a href="selected-policy.json">最终模型与验证／测试指标</a> · <a href="selected-policy.pt">模型检查点</a> · <a href="catalog.json">数据划分</a></p>
<table><tr><th>方法</th><th>种子数</th><th>参数量</th><th>验证星数</th><th>验证摧毁率</th><th>验证加权分</th><th>测试星数</th><th>测试摧毁率</th><th>测试三星率</th></tr>{table}</table>
<img src="long-architecture-curves.png"><img src="performance.png"><details><summary>历史探索曲线</summary><img src="curves.png"></details><p>终局奖励：2×星数 + 摧毁率/100；三星全毁额外加 0.1×剩余秒数/180。进攻可用档案为显式生成的同本等级配置，防守数据保持原样。</p>''')
    return result


def main(root):
    root=root.resolve()
    plan=json.loads((root/'study-plan.json').read_text()) if (root/'study-plan.json').exists() else {}
    variants=plan.get('variants',['ff-mc','gru-mc','ff-gae','ff-repeat2','ff-batch64'])
    # Explore every configuration once before spending slots on replication.
    run_names=plan.get('run_names',variants+[v+'-seed29' for v in variants])
    total=len(run_names)
    for variant in variants:
        if variant+'-seed29' not in run_names:continue
        d=root/(variant+'-seed29');d.mkdir(exist_ok=True)
        c=json.loads((root/variant/'config.json').read_text());c['seed']=29;write(d/'config.json',c)
    retries={};last_report=0
    while True:
        jobs=json.loads((root/'jobs.json').read_text());active=[];failed=[]
        paused_runs=set(json.loads((root/'paused-runs.json').read_text()).get('runs',[])) if (root/'paused-runs.json').exists() else set()
        for job in jobs['jobs']:
            d=root/job['run']
            if job['run'] in paused_runs:
                if alive(job['pid']):
                    latest=d/'latest.pt'; marker=d/'study-pause-pending.json'
                    stamp=latest.stat().st_mtime_ns if latest.exists() else None
                    if not marker.exists():
                        write(marker,dict(checkpoint_mtime_ns=stamp,reason='Prioritize architecture and representation experiments'))
                    elif stamp is not None and stamp!=json.loads(marker.read_text())['checkpoint_mtime_ns'] and not (d/'study-pause.json').exists():
                        os.kill(job['pid'],signal.SIGINT)
                        write(d/'study-pause.json',dict(state='pause_requested',checkpoint_mtime_ns=stamp,pid=job['pid']))
                    active.append(job)
                continue
            if (d/'summary.json').exists():
                if alive(job['pid']):active.append(job)
                continue
            audit_path=root/'idle-optimization-audit.json';perf_marker=d/'performance-upgrade.json'
            if audit_path.exists() and not perf_marker.exists() and (d/'manifest.json').exists() and alive(job['pid']):
                audit=json.loads(audit_path.read_text())
                if not audit['identical_actor_inputs'] or not audit['identical_outcomes']:raise RuntimeError('Idle optimization not validated')
                manifest=json.loads((d/'manifest.json').read_text())
                files=('training/layout_rollout.py','coc_battle/native_policy_observer.py','coc_battle/spatial.py')
                loaded=all(manifest['source_sha256'].get(p)==hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files)
                if loaded:
                    write(perf_marker,dict(state='already_loaded',pid=job['pid'],audit=str(audit_path)))
                elif (d/'latest.pt').exists():
                    os.kill(job['pid'],signal.SIGINT);deadline=time.monotonic()+30
                    while alive(job['pid']) and time.monotonic()<deadline:time.sleep(.2)
                    if alive(job['pid']):raise RuntimeError('Worker did not close for performance upgrade')
                    if (d/'failure.json').exists():(d/'failure.json').rename(d/'intentional-performance-restart.json')
                    job=launch(root,job['run'],job['gpu'],resume=True)
                    write(perf_marker,dict(state='resumed_from_checkpoint',pid=job['pid'],audit=str(audit_path)))
                    print(json.dumps(dict(run=job['run'],performance_upgrade=job)),flush=True)
            batch_audit=root/'batched-encoder-audit.json';batch_marker=d/'batched-encoder-upgrade.json'
            if batch_audit.exists() and not batch_marker.exists() and alive(job['pid']):
                if not json.loads(batch_audit.read_text()).get('passed'):raise RuntimeError('Batch encoder audit failed')
                pending=d/'batched-encoder-pending.json'
                latest=d/'latest.pt'
                if latest.exists():
                    stamp=latest.stat().st_mtime_ns
                    if not pending.exists():write(pending,dict(checkpoint_mtime_ns=stamp))
                    elif stamp!=json.loads(pending.read_text())['checkpoint_mtime_ns']:
                        # Switch immediately after a new durable on-policy batch.
                        os.kill(job['pid'],signal.SIGINT);deadline=time.monotonic()+30
                        while alive(job['pid']) and time.monotonic()<deadline:time.sleep(.2)
                        if alive(job['pid']):raise RuntimeError('Worker did not close for batch upgrade')
                        if (d/'failure.json').exists():(d/'failure.json').rename(d/'intentional-batch-restart.json')
                        job=launch(root,job['run'],job['gpu'],resume=True)
                        write(batch_marker,dict(pid=job['pid'],audit=str(batch_audit),checkpoint_mtime_ns=stamp))
                        print(json.dumps(dict(run=job['run'],batched_encoder_upgrade=job)),flush=True)
            parallel_audit=root/'parallel-training-audit.json';parallel_marker=d/'parallel-rollout-upgrade.json'
            settings_path=root/'runtime-settings.json'
            fingerprint=hashlib.sha256(settings_path.read_bytes()).hexdigest() if settings_path.exists() else ''
            installed=json.loads(parallel_marker.read_text()).get('runtime_fingerprint') if parallel_marker.exists() else None
            if parallel_audit.exists() and installed!=fingerprint and alive(job['pid']):
                if json.loads(settings_path.read_text()).get('packed_inference_observations'):
                    for artifact in ('packed-inference-native-audit.json','packed-inference-throughput-audit.json'):
                        if not json.loads((root/artifact).read_text()).get('passed'):raise RuntimeError('Packed inference transport not validated')
                if json.loads(settings_path.read_text()).get('deduplicate_draft_training'):
                    audit=json.loads((root/'draft-training-reuse-audit.json').read_text())
                    if not audit.get('passed') or not any(not r['recurrent'] and r.get('accepted_for_production') for r in audit['reports']):raise RuntimeError('Draft gradient reuse not validated')
                    if json.loads(settings_path.read_text()).get('deduplicate_draft_training_recurrent') and not any(r['recurrent'] and r.get('accepted_for_production') for r in audit['reports']):raise RuntimeError('Recurrent draft reuse has no accepted speedup')
                if not json.loads(parallel_audit.read_text()).get('passed'):raise RuntimeError('Parallel rollout audit failed')
                pending=d/'parallel-rollout-pending.json';latest=d/'latest.pt'
                if latest.exists():
                    stamp=latest.stat().st_mtime_ns
                    pending_state=json.loads(pending.read_text()) if pending.exists() else {}
                    if pending_state.get('runtime_fingerprint')!=fingerprint:
                        write(pending,dict(checkpoint_mtime_ns=stamp,runtime_fingerprint=fingerprint))
                    elif stamp!=pending_state['checkpoint_mtime_ns']:
                        os.kill(job['pid'],signal.SIGINT);deadline=time.monotonic()+60
                        while alive(job['pid']) and time.monotonic()<deadline:time.sleep(.2)
                        if alive(job['pid']):raise RuntimeError('Worker did not close for parallel upgrade')
                        if (d/'failure.json').exists():(d/'failure.json').rename(d/'intentional-parallel-restart.json')
                        job=launch(root,job['run'],job['gpu'],resume=True)
                        print(json.dumps(dict(run=job['run'],parallel_rollout_upgrade=job)),flush=True)
            if not alive(job['pid']):
                count=retries.get(job['run'],0)
                # Retry transient process/transport failures from the last full
                # on-policy batch; deterministic repeated failures stay visible.
                if count<2:
                    retries[job['run']]=count+1
                    if (d/'failure.json').exists():(d/'failure.json').rename(d/f'failure-attempt-{count+1}.json')
                    job=launch(root,job['run'],job['gpu'],resume=(d/'latest.pt').exists())
                else:failed.append(job)
            active.append(job)
        settings=json.loads((root/'runtime-settings.json').read_text()) if (root/'runtime-settings.json').exists() else {}
        import torch
        available_gpus=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else [None]
        for gpu in sorted(available_gpus,key=lambda g:sum(j['gpu']==g for j in active)):
            while sum(j['gpu']==gpu for j in active)<(settings.get('slots_per_gpu',1) if gpu is not None else 1):
                if len(active)>=plan.get('max_active_runs',10):break
                pending=[n for n in run_names if n not in paused_runs and n not in {j['run'] for j in active} and not (root/n/'summary.json').exists()]
                pending=[n for n in pending if not json.loads((root/n/'config.json').read_text()).get('continue_from_run') or (root/json.loads((root/n/'config.json').read_text())['continue_from_run']/'summary.json').exists()]
                if not pending:break
                name=pending[0];active.append(launch(root,name,gpu,resume=(root/name/'latest.pt').exists()))
        jobs['jobs']=active;write(root/'jobs.json',jobs)
        completed=sum((root/name/'summary.json').exists() for name in run_names)
        summary=summarize(root,complete=False)
        if completed==total and not active:
            from select_study_policy import main as select_policy
            select_policy(root)
            summary=summarize(root,complete=True)
            print(json.dumps(summary,ensure_ascii=False),flush=True);return
        write(root/'study-failures.json',dict(state='failed' if failed else 'healthy',failed=failed,completed=completed,retries=retries))
        if time.monotonic()-last_report>=60:
            print(json.dumps(dict(completed=completed,total=total,active=active,failed=failed),ensure_ascii=False),flush=True);last_report=time.monotonic()
        time.sleep(15)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root)
