"""Frozen-reference probabilities/gradients and IPC actor throughput audit."""
import json,time,sys,statistics,pickle
from pathlib import Path
from copy import deepcopy
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tests'))
from reference_typed_entity_encoder import TypedEntityEncoder as ReferenceEncoder
from training.spatial_models import SharedSpatialPolicy
from training.observation_transport import inference_observation,entity_arrays
from training.layout_tasks import task_from_record
from coc_battle.army_plan import compile_army_plan
from coc_battle.spatial import SpatialObserver
BASE=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
OUT=BASE/'typed-memory-comparison-20261121/input-optimization'

def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(1);torch.manual_seed(17)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((BASE/'typed-memory-gru-fresh-20261121/config.json').read_text())
    records=[r for r in json.loads((BASE/'th11-ordinary-home-21train-6validation-v1.json').read_text())['eligible'] if r['split']=='train'][:8]
    observations=[]
    for record in records:
        s,_=task_from_record(record,1500000);s=compile_army_plan(s,cfg['fixed_attack']['profile'],cfg['fixed_attack']['plan'])
        s.update(policy_input_encoding='typed-entities-v1',policy_native_positions=True,policy_position_subdivisions=2)
        observations.append(SpatialObserver(s,cfg['fixed_attack']['profile']).build(dict(step=0,destruction=0,ended=False,inventory=[]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000)))
    start=time.perf_counter();packed=[pickle.loads(pickle.dumps(inference_observation(o),protocol=5)) for o in observations];pack_seconds=time.perf_counter()-start
    legacy=[]
    for o in observations:
        p=dict(o);p['entity_arrays']=entity_arrays(p.pop('entities'));legacy.append(p)
    reports=[]
    for memory in ['gru','causal-transformer']:
        model=SharedSpatialPolicy(architecture='hybrid',map_channels=32,residual_blocks=2,native_positions=True,input_encoding='typed-entities-v1',memory_architecture=memory).to('cuda:0').eval()
        reference=deepcopy(model);enc=ReferenceEncoder(model.backbone.typed_encoder.types.num_embeddings).to(model.device)
        enc.load_state_dict(model.backbone.typed_encoder.state_dict());reference.backbone.typed_encoder=enc
        object.__setattr__(reference.combat,'backbone',reference.backbone);object.__setattr__(reference.draft,'backbone',reference.backbone)
        with torch.no_grad():
            old=reference.combat.act_batch(legacy,greedy=True);new=model.combat.act_batch(packed,greedy=True)
        assert [r[0] for r in old]==[r[0] for r in new],'Greedy actions differ'
        states=[None,None];logps=[]
        for current,inputs,actions,index in [(reference,legacy,old,0),(model,packed,new,1)]:
            fused,maps=current.backbone.forward_batch(inputs);hidden,_=current.combat.memory_step(fused,None)
            lp,_,_=current.combat.evaluate_encoded_batch(inputs,[a[0] for a in old],hidden,maps)
            (lp*torch.arange(1,9,device=lp.device)).mean().backward();logps.append(lp.detach())
        a=[];b=[]
        for (name,p),(_,q) in zip(reference.named_parameters(),model.named_parameters()):
            assert (p.grad is None)==(q.grad is None),name
            if p.grad is not None:a.append(p.grad.flatten());b.append(q.grad.flatten())
        a=torch.cat(a);b=torch.cat(b);relative=float((a-b).norm()/a.norm());error=float((logps[0]-logps[1]).abs().max())
        assert relative<.0001 and error<.0001,(relative,error)
        times={}
        for label,m,inputs in [('reference',reference,legacy),('optimized',model,packed)]:
            rows=[]
            with torch.no_grad():
                m.combat.act_batch(inputs,greedy=True);torch.cuda.synchronize()
                for _ in range(5):
                    torch.cuda.synchronize();start=time.perf_counter();m.combat.act_batch(inputs,greedy=True);torch.cuda.synchronize();rows.append(time.perf_counter()-start)
            times[label]=dict(median_seconds=statistics.median(rows),seconds=rows)
        reports.append(dict(memory=memory,max_logprob_error=error,gradient_relative_error=relative,greedy_actions_equal=True,benchmark=times,speedup=times['reference']['median_seconds']/times['optimized']['median_seconds']))
        del model,reference,enc;torch.cuda.empty_cache()
    report=dict(passed=True,scope='8 different actual TRAIN layouts, actual fixed new army, initial public snapshots; same model parameters; full native-position policies; numeric IPC pickle roundtrip',batch=8,entities=[len(o['entities']) for o in observations],worker_pack_with_pickle_seconds=pack_seconds,reports=reports)
    (OUT/'reference-equivalence.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
