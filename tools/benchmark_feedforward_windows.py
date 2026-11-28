"""Compare PPO compute windows on frozen original-engine trajectories."""
import copy,hashlib,json,random,statistics,time
from pathlib import Path
import torch
from tools.benchmark_numeric_replay import model_from
from training.shared_learner import SharedPPOLearner
from training.models import parameter_vector

def main():
    torch.set_num_threads(1);torch.cuda.set_device(4);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');path=root/'feedforward-replay-native-fixture.pt';fixture=torch.load(path,map_location='cpu',weights_only=False);state=fixture['state'];entries=fixture['entries'];base=model_from(state['config']);base.load_state_dict(state['model']);original=parameter_vector(base).cpu();trials=[];vectors={}
    for i,window in enumerate((64,64,128,256,256,128,64)):
        model=copy.deepcopy(base);model.backbone.deduplicate_draft=True;learner=SharedPPOLearner(model,epochs=3,minibatch_episodes=4,target_kl=None,advantage_method='mc');learner.optimizer.load_state_dict(copy.deepcopy(state['optimizer']));learner.numeric_replay=True;learner.feedforward_window=window
        random.seed(31);torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();update=learner.update(entries);torch.cuda.synchronize();seconds=time.perf_counter()-start
        if i:
            trials.append(dict(window=window,seconds=seconds,peak_additional_memory_bytes=torch.cuda.max_memory_allocated()-before,optimizer_steps=update['optimizer_steps'],initial_replay_error=update['initial_replay_max_abs_log_ratio']));vectors[window]=parameter_vector(model).cpu();print(json.dumps(trials[-1]),flush=True)
        del model,learner
    baseline=statistics.mean(t['seconds'] for t in trials if t['window']==64);comparisons=[]
    for window in (128,256):
        difference=vectors[window]-vectors[64];maximum=float(difference.abs().max());relative=float(difference.norm()/(vectors[64]-original).norm());assert maximum<1e-4 and relative<.01,(window,maximum,relative)
        seconds=statistics.mean(t['seconds'] for t in trials if t['window']==window);comparisons.append(dict(window=window,speedup=baseline/seconds,maximum_updated_parameter_difference=maximum,relative_update_difference=relative))
    result=dict(timestamp=time.time(),passed=True,fixture=str(path),fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),trials=trials,comparisons=comparisons,scope='Same four native FF train trajectories, source Adam state, MC objective, three epochs and three optimizer steps; symmetric warmed 64/128/256/256/128/64 ordering; only forward/backward chunk size changes.')
    (root/'feedforward-window-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
