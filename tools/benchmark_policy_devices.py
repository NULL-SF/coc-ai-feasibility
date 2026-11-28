"""Device timings on the selected GRU and frozen native PPO replay.

Never writes a trained checkpoint or modifies study selection/test results.
"""
import argparse,copy,hashlib,json,random,statistics,time
from pathlib import Path
import numpy as np
import torch
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['inference','update'],default='inference');a=p.parse_args()
 root=Path('runs/layout-exploration-20261116');out=Path('runs/device-throughput-20261117');out.mkdir(exist_ok=True)
 manifest=json.loads((root/'selected-policy.json').read_text());selected=Path(manifest['checkpoint']);selected_state=torch.load(selected,map_location='cpu',weights_only=False)
 fixture_path=root/'recurrent-replay-native-fixture.pt';fixture=torch.load(fixture_path,map_location='cpu',weights_only=False)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 configs=[('cpu',n) for n in (1,4,8,16)]+[(f'cuda:{i}',1) for i in range(torch.cuda.device_count())]
 results=[];reference=None
 def sync(device):
  if device.startswith('cuda'):torch.cuda.synchronize(device)
 def save():
  report=dict(timestamp=time.time(),mode=a.mode,selected_checkpoint=str(selected),selected_checkpoint_sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),replay_fixture=str(fixture_path),replay_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),rows=results,scope='Model-side benchmark only. Inference uses selected policy and original host observations, includes feature packing, input copies and action readback; no native battle/reset or IPC. PPO update uses the frozen replay matching its own original model/Adam state, same GRU architecture, not the selected weights. Warm timings; CUDA synchronized; TF32 disabled. No study weights or held-out evaluation changed.')
  (out/f'{a.mode}.json').write_text(json.dumps(report,indent=2))
 if a.mode=='inference':
  entries=fixture['entries'];observations=[]
  for i in range(64):
   steps=entries[i%len(entries)]['combat'];observations.append(steps[min(len(steps)-1,(i//len(entries))*len(steps)//16)]['observation'])
  for device,threads in configs:
   torch.set_num_threads(threads);model=SharedSpatialPolicy(recurrent=True).to(device);model.load_state_dict(selected_state['model']);model.eval()
   check=model.combat.act_batch(observations[:16],greedy=True)
   values=np.asarray([[o[1],o[2]] for o in check]);actions=[o[0] for o in check]
   if reference is None:reference=(values,actions)
   maximum=float(np.max(np.abs(values-reference[0])));agreements=sum(x==y for x,y in zip(actions,reference[1]))
   assert np.isfinite(values).all();np.testing.assert_allclose(values,reference[0],atol=2e-4,rtol=2e-4)
   for batch in (1,4,16,32,64):
    obs=observations[:batch]
    for _ in range(4):model.combat.act_batch(obs,greedy=False)
    samples=[]
    for _ in range(3):
     sync(device);start=time.perf_counter()
     for _ in range(8):model.combat.act_batch(obs,greedy=False)
     sync(device);samples.append((time.perf_counter()-start)/8)
    seconds=statistics.median(samples);row=dict(device=device,cpu_threads=threads,batch=batch,seconds_per_batch=seconds,decisions_per_second=batch/seconds,samples_seconds=samples,greedy_checks=16,greedy_action_agreements=agreements,max_logprob_value_difference=maximum)
    results.append(row);save();print(json.dumps(row),flush=True)
   del model
 else:
  source=fixture['state'];entries=fixture['entries']
  for device,threads in configs:
   torch.set_num_threads(threads);samples=[];deltas=[]
   for repeat in range(4):
    model=SharedSpatialPolicy(recurrent=True).to(device);model.load_state_dict(source['model'])
    learner=SharedPPOLearner(model,epochs=1,minibatch_episodes=4,target_kl=None,advantage_method='mc');learner.optimizer.load_state_dict(copy.deepcopy(source['optimizer']));learner.vectorized_recurrent=True;learner.numeric_replay=True
    random.seed(31);sync(device);start=time.perf_counter();update=learner.update(entries);sync(device);seconds=time.perf_counter()-start
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(update['parameter_deltas'][k]>0 for k in ('backbone','draft','combat'))
    if repeat:samples.append(seconds);deltas.append(update['parameter_deltas'])
    print(json.dumps(dict(device=device,cpu_threads=threads,repeat=repeat,seconds=seconds,warmup=repeat==0)),flush=True)
    del learner,model
   seconds=statistics.median(samples);row=dict(device=device,cpu_threads=threads,seconds_per_update=seconds,samples_seconds=samples,episodes=len(entries),draft_steps=sum(len(e['draft']) for e in entries),combat_steps=sum(len(e['combat']) for e in entries),parameter_deltas=deltas)
   results.append(row);save()
if __name__=='__main__':main()
