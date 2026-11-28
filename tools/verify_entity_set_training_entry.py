"""One bounded four-card end-to-end preflight, never a formal training run."""
import argparse,json
from pathlib import Path
from training.layout_exploration import train


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--multi-gpu-inference',action='store_true');p.add_argument('--single-gpu',action='store_true');args=p.parse_args()
 args.output.mkdir(parents=True,exist_ok=True)
 catalog=json.loads(Path('runs/free-army-all-townhalls-20261121/catalog.json').read_text())
 selected=[next(r for r in catalog['eligible'] if r['entry']['townhall']==11 and r['split']==split) for split in ('train','validation')]
 catalog=dict(catalog,eligible=selected,summary=dict(raw=2,eligible=2,rejected=0,splits={'train':1,'validation':1},townhalls={'11':2}))
 config=json.loads(Path('configs/entity-set-autonomous-v1.json').read_text())
 config.update(seed=122,repeats=2,batch_battles=4,minibatch_episodes=4,ppo_epochs=1,eval_cases=1,eval_repeats=1,
               evaluate_every=1,greedy_every=0,minimum_updates=1,maximum_updates=1,patience=1)
 config['runtime_overrides'].update(rollout_workers=2,inference_max_batch=2)
 if args.multi_gpu_inference:config['runtime_overrides'].update(rollout_workers=4,inference_max_batch=4,multi_gpu_inference=True)
 if args.single_gpu:
  if args.multi_gpu_inference:raise ValueError('Conflicting inference modes')
  config['training_devices']=['cuda:0'];config['runtime_overrides']['multi_gpu_inference']=False
 (args.output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
 (args.output/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')
 train(config,args.output/'run',catalog,device='cuda:0',resume=False)

if __name__=='__main__':main()
