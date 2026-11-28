"""Explicit training entry for the delivered architecture. Never auto-started."""
from pathlib import Path
import argparse,os,sys,shlex,json,time
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',required=True);p.add_argument('--optimizer-steps',type=int,default=4096)
p.add_argument('--seed',type=int,default=17);p.add_argument('--resume')
p.add_argument('--devices',nargs='+',default=['cuda:0'],help='Visible CUDA device names; repeat original layout with cuda:0 cuda:1 cuda:3 cuda:4')
p.add_argument('--workers',type=int,default=32)
p.add_argument('--print-command',action='store_true');a=p.parse_args()
command=[sys.executable,'-u','-m','training.unified_run',
 '--output',str(Path(a.output).resolve()),'--catalog',str(ROOT/'catalog.json'),
 '--architecture','legacy','--device',a.devices[0],'--learner-devices',*a.devices,
 '--learner-execution','threads','--learner-microbatches',*(['32']*len(a.devices)),'--precision','fp32','--tick-unit','1',
 '--inference-devices',a.devices[0],'--workers',str(a.workers),'--inference-batch','32','--inference-wait','.003',
 '--replay-window','256','--optimizer-steps',str(a.optimizer_steps),'--ppo-epochs','4','--learning-rate','6e-5',
 '--backbone-learning-rate','2e-5','--entropy','.003','--target-kl','none','--groups','4','--group-size','8',
 '--evaluate-every','32','--evaluation-size','64','--seed',str(a.seed),'--threads','1']
if a.resume:command+=['--resume',str(Path(a.resume).resolve())]
if a.print_command:print('cd '+shlex.quote(str(ROOT/'runtime'))+' && PYTHONPATH='+shlex.quote(str(ROOT/'runtime'))+' '+shlex.join(command));sys.exit(0)
pointer=PROJECT/'runs/current-unified-run.json';pointer.parent.mkdir(exist_ok=True)
pending=pointer.with_suffix('.json.tmp');pending.write_text(json.dumps(dict(run=str(Path(a.output).resolve()),pid=os.getpid(),started_at=time.time())))
pending.replace(pointer)
env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'runtime'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:False')
os.chdir(ROOT/'runtime');os.execve(command[0],command,env)
