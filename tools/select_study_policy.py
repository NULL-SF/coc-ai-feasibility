"""After the full study, audit results and expose the selected policy checkpoint."""
import argparse,hashlib,json,os,time
from pathlib import Path

def main(root):
    root=root.resolve();plan=json.loads((root/'study-plan.json').read_text())
    names=plan.get('run_names',[name for variant in plan['variants'] for name in (variant,variant+'-seed29')])
    finished=[name for name in names if (root/name/'summary.json').exists()]
    if len(finished)!=len(names):
        print(json.dumps(dict(state='waiting_for_study',completed=len(finished),total=len(names))));return
    from audit_layout_study import main as audit
    audit(root)
    results={name:json.loads((root/name/'summary.json').read_text()) for name in names}
    variants=({n:[n] for n in plan['selection_run_names']} if 'selection_run_names' in plan else {v:[v,v+'-seed29'] for v in plan['variants']})
    from current_best_policy import validation_rank
    ranks={v:tuple(sum(validation_rank(results[n]['full_validation'])[i] for n in runs)/len(runs) for i in range(3)) for v,runs in variants.items()}
    means={v:sum(results[n]['full_validation']['mean_score'] for n in runs)/len(runs) for v,runs in variants.items()}
    winner=max(ranks,key=lambda v:(ranks[v],v))
    selected=max(variants[winner],key=lambda n:(validation_rank(results[n]['full_validation']),n))
    summary=results[selected];checkpoint=Path(summary['best_checkpoint']).resolve()
    manifest=json.loads((root/selected/'manifest.json').read_text())
    catalog_path=root/'catalog.json';catalog=json.loads(catalog_path.read_text())
    result=dict(schema='coc-selected-study-policy-v1',timestamp=time.time(),variant=winner,run=selected,
        checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        selected_version=summary['selected_version'],config=summary['config'],parameters=manifest['parameters'],
        evaluation_protocol=dict(policy='sampled',validation_seed_start=71000,test_seed_start=91000,full_split_order='catalog order',catalog_sha256=hashlib.sha256(catalog_path.read_bytes()).hexdigest(),account_policy=catalog['account_policy']),
        selection=plan.get('selection','Validation stars, destruction, then three-star time; independent test excluded.'),
        variant_mean_validation_score=means[winner],selected_full_validation=summary['full_validation'],
        independent_test_report=summary['test'],worker_source_snapshot=manifest['source_snapshot'])
    temporary=root/'selected-policy.json.tmp';temporary.write_text(json.dumps(result,indent=2));temporary.replace(root/'selected-policy.json')
    link=root/'selected-policy.pt.tmp'
    if link.is_symlink():link.unlink()
    os.symlink(os.path.relpath(checkpoint,root),link);link.replace(root/'selected-policy.pt')
    print(json.dumps(result))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args();main(args.root)
