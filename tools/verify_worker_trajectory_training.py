"""Compare one real native trajectory PPO update before/after worker-side packing."""
import copy,json,random,time,pickle,os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import torch
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner
from training.observation_transport import inference_observation
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 state=torch.load(ROOT/'th11-complete-multi-wait/best.pt',map_location='cpu',weights_only=False);case=torch.load(ROOT/'control-learning-diagnosis/success-trajectory.pt',map_location='cpu',weights_only=False)
 assert case['episode']['label']=='control-diagnosis' and case['episode']['version']==state['version']
 observations=[s['observation'] for s in case['steps']];raw=[dict(version=state['version'],combat=case['steps'])];packed=copy.deepcopy(raw)
 for step in packed[0]['combat']:step['observation']=inference_observation(step['observation'])
 raw_bytes=pickle.dumps(raw,protocol=5);packed_bytes=pickle.dumps(packed,protocol=5)
 report=dict(scope='One real successful TRAIN original-CPU battle, identical actions and data; one CPU PPO update each for exact packing parity plus one GPU packed PPO update, numeric replay on all. Verification only: trained weights discarded.',native_decisions=len(case['steps']),raw_pickle_bytes=len(raw_bytes),packed_pickle_bytes=len(packed_bytes),updates=[])
 models=[]
 for name,data in [('central-pack',raw),('worker-pack',pickle.loads(packed_bytes))]:
  m=SharedSpatialPolicy(recurrent=True);m.load_state_dict(state['model']);learner=SharedPPOLearner(m,epochs=1,minibatch_episodes=1,gae_lambda=.999);learner.numeric_replay=True;learner.vectorized_recurrent=True;learner.version=state['version'];random.seed(83);torch.manual_seed(83)
  t=time.perf_counter();stats=learner.update(data);report['updates'].append(dict(mode=name,seconds=time.perf_counter()-t,replay_error=stats.get('initial_replay_max_abs_log_ratio'),parameter_delta_norm=stats['parameter_delta_norm'],combat=stats.get('combat')));models.append(m)
 gpu=SharedSpatialPolicy(recurrent=True).to('cuda:2');gpu.load_state_dict(state['model']);check=SharedPPOLearner(gpu,epochs=1,minibatch_episodes=1,gae_lambda=.999);check.numeric_replay=True;check.vectorized_recurrent=True;check.version=state['version'];report['gpu_update']=check.update(packed)
 errors={k:float((v-models[1].state_dict()[k]).abs().max()) for k,v in models[0].state_dict().items()};report['max_weight_difference']=max(errors.values());report['passed']=report['max_weight_difference']==0 and report['gpu_update']['parameter_delta_norm']>0 and all(x['parameter_delta_norm']>0 for x in report['updates']);(ROOT/'inference-speed-fix/real-ppo-parity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);assert report['passed']
if __name__=='__main__':main()
