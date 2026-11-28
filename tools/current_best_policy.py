"""Publish the strongest completed full-validation checkpoint while the study runs."""
import hashlib,json,os,time
from pathlib import Path

SELECTION_REVISION='lexicographic-stars-damage-time-v1'

def validation_rank(metrics):
    # With stars and damage tied, score differs only by the three-star time bonus.
    return (metrics['mean_stars'],metrics['mean_damage'],metrics['mean_score'])

def publish(root):
    root=Path(root).resolve();plan=json.loads((root/'study-plan.json').read_text());names=plan.get('run_names',[])
    candidates=[]
    for name in names:
        path=root/name/'summary.json'
        if path.exists():
            summary=json.loads(path.read_text());candidates.append((validation_rank(summary['full_validation']),name,summary))
    if not candidates:return None
    score,name,summary=max(candidates,key=lambda r:(r[0],r[1]))
    provisional=len(candidates)!=len(names)
    path=root/'current-best-policy.json';checkpoint=Path(summary['best_checkpoint']).resolve()
    if path.exists():
        prior=json.loads(path.read_text())
        if prior['run']==name and prior['selected_version']==summary['selected_version'] and prior['checkpoint_mtime_ns']==checkpoint.stat().st_mtime_ns and prior.get('selection_revision')==SELECTION_REVISION and prior.get('provisional')==provisional and prior.get('completed_candidates')==len(candidates):return prior
    result=dict(schema='coc-current-best-policy-v1',timestamp=time.time(),provisional=provisional,completed_candidates=len(candidates),planned_candidates=len(names),run=name,
        checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),checkpoint_mtime_ns=checkpoint.stat().st_mtime_ns,
        selected_version=summary['selected_version'],config=summary['config'],full_validation=summary['full_validation'],
        selection='Validation stars, then destruction, then three-star time bonus. Independent test excluded.',selection_revision=SELECTION_REVISION,
        scope='Completed candidates only; extended comparisons in progress' if provisional else 'All planned candidates completed')
    temporary=path.with_suffix('.json.tmp');temporary.write_text(json.dumps(result,indent=2));temporary.replace(path)
    link=root/'current-best-policy.pt.tmp'
    if link.exists() or link.is_symlink():link.unlink()
    os.symlink(os.path.relpath(checkpoint,root),link);link.replace(root/'current-best-policy.pt')
    return result

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);print(json.dumps(publish(parser.parse_args().root)))
