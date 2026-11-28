"""Same real trajectories/weights/optimizer, ABBA input-cache timing."""
from copy import deepcopy
import json
from pathlib import Path
import time
import torch
from tools import benchmark_entity_set_batch_schedule as benchmark

original=benchmark.MultiGPUGroupLearner.update

def compare(self,episodes):
    weights=deepcopy(self.model.state_dict());optimizer=deepcopy(self.optimizer.state_dict())
    version=self.version
    results=[];reference=None
    for index,enabled in enumerate((False,False,True,True,False)):
        self.model.load_state_dict(weights);self.optimizer.load_state_dict(deepcopy(optimizer));self.version=version
        self.cache_training_inputs=enabled
        for d in self.devices:torch.cuda.synchronize(d)
        start=time.perf_counter();stats=original(self,episodes)
        for d in self.devices:torch.cuda.synchronize(d)
        elapsed=time.perf_counter()-start
        current={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
        if reference is None:reference=current
        difference=max(float((v-reference[k]).abs().max()) for k,v in current.items() if v.is_floating_point())
        assert difference<3e-5,(enabled,difference)
        row=dict(warmup=index==0,cache=enabled,seconds=elapsed,parameter_max_abs_difference=difference,
                 optimizer_steps=stats['optimizer_steps'],transitions=stats['transitions'],
                 cache_stats=stats['training_input_cache'])
        print(json.dumps(row),flush=True);results.append(row)
    report=dict(trials=results,scope='Identical real 32-episode batch, checkpoint and Adam state reset for every trial; four GPUs, four optimizer steps; warmup then ABBA.')
    Path('runs/entity-set-input-cache-20261122/report.json').write_text(json.dumps(report,indent=2)+'\n')
    raise SystemExit(0)

benchmark.MultiGPUGroupLearner.update=compare
if __name__=='__main__':benchmark.main()
