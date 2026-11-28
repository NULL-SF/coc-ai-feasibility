"""Audit finished study runs against their fixed catalog and saved checkpoints."""
import argparse,hashlib,json,math,time,zipfile
from pathlib import Path
import torch

def check_metrics(result):
    rows=result['results'];n=len(rows)
    assert n==result['cases'] and len({row['layout_id'] for row in rows})==n
    for row in rows:
        s,d,t=row['stars'],row['damage'],row['remaining']
        assert s in (0,1,2,3) and 0<=d<=100 and row['rejected_commands']==0
        if s==3:assert d==100 and 0<=t<=180
        expected=2*s+d/100+(.1*t/180 if s==3 else 0)
        assert math.isclose(row['score'],expected,abs_tol=1e-9)
    for key,expected in dict(mean_score=sum(row['score'] for row in rows)/n,
        mean_stars=sum(row['stars'] for row in rows)/n,mean_damage=sum(row['damage'] for row in rows)/n,
        three_star_rate=sum(row['stars']==3 for row in rows)/n).items():
        assert math.isclose(result[key],expected,abs_tol=1e-9),(key,result[key],expected)

def main(root):
    torch.set_num_threads(1)
    catalog=json.loads((root/'catalog.json').read_text());plan=json.loads((root/'study-plan.json').read_text())
    expected={split:{r['entry']['id'] for r in catalog['eligible'] if r['split']==split} for split in ('train','validation','test')}
    reports=[]
    run_names=plan.get('run_names',[name for variant in plan['variants'] for name in (variant,variant+'-seed29')])
    for name in run_names:
        d=root/name
        if not (d/'summary.json').exists():continue
        summary=json.loads((d/'summary.json').read_text());config=json.loads((d/'config.json').read_text())
        assert summary['config']==config
        assert summary['updates']>=config['minimum_updates'] and summary['patience']>=config['patience']
        assert summary['unique_train_layouts']==len(expected['train'])
        selected=Path(summary['best_checkpoint']);state=torch.load(selected,map_location='cpu',weights_only=False)
        assert state['version']==summary['selected_version'] and state['config']==config
        assert state['model'] and all(torch.isfinite(v).all().item() for v in state['model'].values())
        for split in ('validation','test'):
            metrics=json.loads((d/f'{split}-{summary["updates"]:04d}.json').read_text());check_metrics(metrics)
            assert {row['layout_id'] for row in metrics['results']}==expected[split]
            reported=summary['full_validation' if split=='validation' else 'test']
            for key,value in reported.items():assert math.isclose(metrics[key],value,abs_tol=1e-9)
        initial=json.loads((d/'initial-test.json').read_text());check_metrics(initial)
        assert {row['layout_id'] for row in initial['results']}==expected['test']
        for key,value in summary['initial_test'].items():assert math.isclose(initial[key],value,abs_tol=1e-9)
        manifest=json.loads((d/'manifest.json').read_text());snapshot=Path(manifest['source_snapshot'])
        with zipfile.ZipFile(snapshot) as archive:
            for source,digest in manifest['source_sha256'].items():assert hashlib.sha256(archive.read(source)).hexdigest()==digest
        reports.append(dict(run=name,updates=summary['updates'],selected_version=summary['selected_version'],
            full_validation_cases=len(expected['validation']),test_cases=len(expected['test']),
            selected_checkpoint_sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),
            final_worker_source_snapshot=str(snapshot),passed=True))
    result=dict(timestamp=time.time(),passed=True,completed_runs_checked=len(reports),planned_runs=len(run_names),
        experiment_complete=len(reports)==len(run_names),checks='Convergence gates; full training-layout coverage; selected checkpoint; final validation/test membership; terminal scores; metric means; zero rejected evaluation commands; final worker source snapshot integrity',runs=reports)
    (root/'completed-runs-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='runs'}))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args();main(args.root)
