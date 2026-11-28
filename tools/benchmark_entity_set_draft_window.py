"""Same-input draft cleanup and 16/32/64-state training window comparison."""
from copy import deepcopy
import json
from pathlib import Path
import statistics,time
import torch
from tools import benchmark_entity_set_batch_schedule as benchmark
from training.spatial_draft import DraftBuilder

OUT=Path('runs/entity-set-draft-window-20261122/report.json')
report=dict(draft_trials=[],window_trials=[],selected_actors=1,
    scope='Original engine, one GPU actor and 32 CPU workers; one fixed real 32-episode batch, group8, four training GPUs, four optimizer steps. Identical weights/Adam state restored for each compute-window trial. No four-GPU inference re-test.')
original_update=benchmark.MultiGPUGroupLearner.update
original_sample=benchmark.sample_plans
original_init=DraftBuilder.__init__

def sample(head,tasks,**kwargs):
    state=deepcopy(head.backbone.state_dict());reference=None;result=None
    try:
        for index,legacy in enumerate((True,True,False,False,True)):
            def initialize(self,*args,**kw):
                kw['legacy_fields']=legacy;original_init(self,*args,**kw)
            DraftBuilder.__init__=initialize
            head.backbone.load_state_dict(state);torch.manual_seed(17000)
            torch.cuda.synchronize(head.device);began=time.perf_counter()
            result=original_sample(head,tasks,**kwargs)
            torch.cuda.synchronize(head.device);elapsed=time.perf_counter()-began
            plans=[plan for plan,_ in result]
            if reference is None:reference=plans
            assert plans==reference,'Draft plan changed after legacy-field removal'
            row=dict(warmup=index==0,legacy_fields=legacy,seconds=elapsed,decisions=sum(len(ds) for _,ds in result),identical_plans=True)
            report['draft_trials'].append(row);print(json.dumps(row),flush=True)
        # Return a fresh cleaned draft with precisely the same starting RNG.
        DraftBuilder.__init__=original_init
        head.backbone.load_state_dict(state);torch.manual_seed(17000)
        return original_sample(head,tasks,**kwargs)
    finally:DraftBuilder.__init__=original_init

def compare(self,episodes):
    weights=deepcopy(self.model.state_dict());optimizer=deepcopy(self.optimizer.state_dict());version=self.version
    reference=None
    for index,window in enumerate((16,16,32,64,64,32,16)):
        self.model.load_state_dict(weights);self.optimizer.load_state_dict(deepcopy(optimizer));self.version=version
        self.feedforward_window=window
        for d in self.devices:torch.cuda.synchronize(d);torch.cuda.reset_peak_memory_stats(d)
        began=time.perf_counter();stats=original_update(self,episodes)
        for d in self.devices:torch.cuda.synchronize(d)
        elapsed=time.perf_counter()-began
        current={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items() if v.is_floating_point()}
        if reference is None:reference=current
        difference=max(float((v-reference[k]).abs().max()) for k,v in current.items())
        assert difference<3e-5,(window,difference)
        assert stats['optimizer_steps']==4 and stats['initial_replay_max_abs_log_ratio']<1e-4
        row=dict(warmup=index==0,window=window,seconds=elapsed,parameter_max_abs_difference=difference,
            replay_error=stats['initial_replay_max_abs_log_ratio'],optimizer_steps=stats['optimizer_steps'],transitions=stats['transitions'],
            peak_allocated_bytes={str(d):torch.cuda.max_memory_allocated(d) for d in self.devices})
        print(json.dumps(row),flush=True);report['window_trials'].append(row)
    report['window_summary']=[dict(window=w,seconds=statistics.mean(t['seconds'] for t in report['window_trials'] if not t['warmup'] and t['window']==w)) for w in (16,32,64)]
    best=min(report['window_summary'],key=lambda r:r['seconds'])
    report['selected_window']=best['window'] if best['seconds']<report['window_summary'][0]['seconds']*.97 else 16
    report['draft_summary']=[dict(legacy_fields=v,seconds=statistics.mean(t['seconds'] for t in report['draft_trials'] if not t['warmup'] and t['legacy_fields']==v)) for v in (True,False)]
    OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'draft_summary':report['draft_summary'],'window_summary':report['window_summary'],'selected_window':report['selected_window']}),flush=True)
    raise SystemExit(0)

benchmark.sample_plans=sample
benchmark.MultiGPUGroupLearner.update=compare
if __name__=='__main__':benchmark.main()
