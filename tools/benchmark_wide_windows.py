"""CNN compute-window timing and memory on fixed native observations/actions."""
import argparse,copy,hashlib,io,json,random,statistics,time
from pathlib import Path
import torch
from tools.benchmark_numeric_replay import model_from
from training.shared_learner import SharedPPOLearner
from training.models import parameter_vector

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='append');parser.add_argument('--window',type=int,default=128);parser.add_argument('--output',default='wide-feedforward-window-audit.json');args=parser.parse_args()
    torch.set_num_threads(1);torch.cuda.set_device(4);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');fixture_path=root/'feedforward-replay-native-fixture.pt';fixture=torch.load(fixture_path,map_location='cpu',weights_only=False);reports=[]
    for name in (args.run or ('ff-wide128','ff-wide256')):
        checkpoint=root/name/'best.pt'
        if not checkpoint.exists():checkpoint=root/name/'latest.pt'
        source_bytes=checkpoint.read_bytes();source_sha=hashlib.sha256(source_bytes).hexdigest();archive=root/'performance-candidates/window-sources';archive.mkdir(parents=True,exist_ok=True);captured=archive/(name+'-'+source_sha[:12]+'.pt')
        if not captured.exists():captured.write_bytes(source_bytes)
        state=torch.load(io.BytesIO(source_bytes),map_location='cpu',weights_only=False);base=model_from(state['config']);base.load_state_dict(state['model']);base.backbone.deduplicate_draft=True;entries=copy.deepcopy(fixture['entries'])
        # These native actions were sampled by another policy. Re-evaluate their
        # LP/value for a numerical compute comparison, never a quality trial.
        with torch.no_grad():
            for phase in ('draft','combat'):
                steps=[s for e in entries for s in e[phase]]
                for first in range(0,len(steps),64):
                    chunk=steps[first:first+64];lp,value,_=getattr(base,phase).evaluate_batch([s['observation'] for s in chunk],[s['action'] for s in chunk])
                    for step,l,v in zip(chunk,lp.cpu().tolist(),value.cpu().tolist()):step.update(log_prob=l,value=v)
        original=parameter_vector(base).cpu();trials=[];vectors={}
        for i,window in enumerate((64,64,args.window,args.window,64)):
            model=copy.deepcopy(base);learner=SharedPPOLearner(model,epochs=3,minibatch_episodes=4,target_kl=None,advantage_method='mc');learner.optimizer.load_state_dict(copy.deepcopy(state['optimizer']));learner.numeric_replay=True;learner.feedforward_window=window
            random.seed(31);torch.cuda.synchronize();before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();update=learner.update(entries);torch.cuda.synchronize();seconds=time.perf_counter()-start
            if i:
                trials.append(dict(window=window,seconds=seconds,peak_additional_memory_bytes=torch.cuda.max_memory_allocated()-before,optimizer_steps=update['optimizer_steps'],initial_replay_error=update['initial_replay_max_abs_log_ratio']));vectors[window]=parameter_vector(model).cpu();print(json.dumps(dict(run=name,**trials[-1])),flush=True)
            del model,learner
        difference=vectors[args.window]-vectors[64];maximum=float(difference.abs().max());relative=float(difference.norm()/(vectors[64]-original).norm());assert maximum<1e-4 and relative<.01,(name,maximum,relative)
        speedup=statistics.mean(t['seconds'] for t in trials if t['window']==64)/statistics.mean(t['seconds'] for t in trials if t['window']==args.window)
        reports.append(dict(run=name,checkpoint_sha256=source_sha,checkpoint_snapshot=str(captured),source_version=state['version'],window=args.window,passed=True,accepted=speedup>1.03,speedup=speedup,maximum_updated_parameter_difference=maximum,relative_update_difference=relative,trials=trials));del base
    result=dict(timestamp=time.time(),passed=True,fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),reports=reports,scope=f'Fixed native observations/actions re-evaluated under each checkpoint; compute/numerical/memory benchmark, not an on-policy training trial. Same source Adam state, shuffle, three MC epochs and optimizer steps; warm ABBA 64/{args.window}/{args.window}/64.')
    (root/args.output).write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
