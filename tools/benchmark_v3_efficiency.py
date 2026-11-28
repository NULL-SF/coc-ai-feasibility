"""Paired pre/post v3 efficiency adaptation: same weights and real TRAIN input.

Actor/replay component benchmark, not complete native-rollout throughput.
"""
import importlib.util
import json
from pathlib import Path
import sys
import time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.unified_v3_policy import UnifiedV3Policy
from coc_battle.unified_draft import UnifiedDraft
from training.layout_tasks import task_from_record,permanent_attack_profile
from training.unified_transport import prepare,restore

OUT=ROOT/'runs/network-v3-efficiency-20261123'


def load(name,path):
    spec=importlib.util.spec_from_file_location('training.'+name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def reference():
    directory=OUT/'reference-source'
    enc=load('_reference_v3_set',directory/'v3_set_encoder.py')
    back=load('_reference_v3_backbone',directory/'v3_backbone.py')
    back.RecursiveSetEncoder=enc.RecursiveSetEncoder;back.SetTransformer=enc.SetTransformer
    back.typed_json=enc.typed_json;back.sinusoidal=enc.sinusoidal
    actor=load('_reference_v3_actor',directory/'unified_v3_policy.py')
    actor.V3Backbone=back.V3Backbone;actor.typed_json=enc.typed_json
    return actor.UnifiedV3Policy()


def main():
    torch.set_num_threads(1);torch.manual_seed(8)
    model=UnifiedV3Policy().to('cuda:2');old=reference().to('cuda:2')
    old.load_state_dict(model.state_dict(),strict=True)
    initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    catalog=json.loads((ROOT/'runs/full-attack-coverage-20261122/catalog-permanent.json').read_text())
    items=[t for t in catalog['eligible'] if t['split']=='train' and t['entry']['townhall']==18][:3]
    observations=[]
    for item in items:
        scenario,_=task_from_record(item,8)
        raw=UnifiedDraft(scenario,permanent_attack_profile(18)).observation()
        observations.append(restore(prepare(raw,{},wire=True),{}))
    report=dict(scope='same weights, three actual TH18 TRAIN drafts; repeated frozen input; actor + four Adam replay passes; no native rollout throughput claim',
                layout_ids=[i['entry']['id'] for i in items],entities=[len(o['typed_entities']['entities']) for o in observations],
                resources=[len(o['typed_entities']['resources']) for o in observations],inference=[])
    def save():(OUT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    def sync():torch.cuda.synchronize('cuda:2')
    for m in (old,model):m.act_batch(observations,greedy=True)
    for label,m in [('before',old),('after',model),('after',model),('before',old)]:
        sync();t=time.perf_counter();rows=m.act_batch(observations,greedy=True);sync()
        report['inference'].append(dict(implementation=label,seconds=time.perf_counter()-t))
        save();print(report['inference'][-1],flush=True)
    actions=[r[0] for r in model.act_batch(observations,greedy=True)]
    expected=[r[1] for r in model.act_batch(observations,greedy=True)]
    report['training']=[]
    for label,m in [('before',old),('after',model)]:
        m.load_state_dict(initial);opt=torch.optim.Adam(m.parameters(),lr=6e-5)
        m.begin_training_inputs();times=[];first_error=None
        torch.cuda.reset_peak_memory_stats('cuda:2')
        try:
            for epoch in range(4):
                opt.zero_grad(set_to_none=True);sync();t=time.perf_counter()
                lp,_,entropy=m.evaluate_batch(observations,actions)
                if epoch==0:first_error=max(abs(float(x)-p) for x,p in zip(lp.detach(),expected))
                assert torch.isfinite(lp).all() and torch.isfinite(entropy).all()
                (-lp.mean()-.003*entropy.mean()).backward();opt.step();sync()
                times.append(time.perf_counter()-t)
            stats=m.end_training_inputs()
        except BaseException:
            m.end_training_inputs();raise
        assert first_error<1e-3,first_error
        row=dict(implementation=label,epoch_seconds=times,total_seconds=sum(times),
                 initial_replay_error=first_error,peak_memory_bytes=torch.cuda.max_memory_allocated('cuda:2'),cache=stats)
        report['training'].append(row);save();print(row,flush=True)
    mean=lambda label:sum(r['seconds'] for r in report['inference'] if r['implementation']==label)/2
    report['inference_speedup']=mean('before')/mean('after')
    report['four_pass_training_speedup']=report['training'][0]['total_seconds']/report['training'][1]['total_seconds']
    report['passed']=True;save();print({k:v for k,v in report.items() if k.endswith('speedup')},flush=True)

if __name__=='__main__':main()
