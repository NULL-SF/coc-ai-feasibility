"""Check batched encoder values/gradients and time CUDA forward/backward."""
import json
from pathlib import Path
import time
import torch
from training.spatial_models import SharedSpatialPolicy
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver

def main():
    torch.set_num_threads(1);torch.manual_seed(19)
    torch.backends.cudnn.allow_tf32=False
    model=SharedSpatialPolicy(recurrent=False).cuda()
    from training.layout_tasks import task_from_record
    catalog=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text())
    item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==14)
    scenario,profile=task_from_record(item,19)
    obs=SpatialObserver(scenario,profile).build(phase='draft')
    observations=[obs]*16
    # Include empty and variable sized lists and out-of-grid entities.
    from copy import deepcopy
    observations=[deepcopy(o) for o in observations]
    observations[0]['entities']=[];observations[0]['items']=[]
    observations[1]['entities']=observations[1]['entities'][:1]
    if observations[1]['entities']:observations[1]['entities'][0]['position']=[-1,49]
    def reference_single(obs):
        backbone=model.backbone
        spatial,summary,inventory=backbone._encode_entities(obs)
        maps=backbone.map_encoder(torch.cat((backbone._tensor(obs['grid']),spatial.view(64,48,48)),0)[None])
        fused=backbone.fusion(torch.cat((backbone.map_pool(maps),summary.flatten(1),inventory,backbone.global_encoder(backbone._tensor(obs['global'])[None])),1))
        return fused,maps
    def run(batch):
        if batch:
            fused,maps=model.backbone.forward_batch(observations)
        else:
            outputs=[reference_single(o) for o in observations]
            fused=torch.cat([o[0] for o in outputs]);maps=torch.cat([o[1] for o in outputs])
        loss=fused.square().mean()+maps.square().mean()
        loss.backward();return fused.detach(),maps.detach()
    model.zero_grad(set_to_none=True);reference=run(False)
    gradients={k:p.grad.clone() for k,p in model.backbone.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True);batched=run(True)
    max_output_error=max(float((a-b).abs().max()) for a,b in zip(reference,batched))
    max_gradient_error=max(float((p.grad-gradients[k]).abs().max()) for k,p in model.backbone.named_parameters() if k in gradients)
    for a,b in zip(reference,batched):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
    for k,p in model.backbone.named_parameters():
        if k in gradients:torch.testing.assert_close(p.grad,gradients[k],atol=2e-5,rtol=2e-3)
    timings={}
    for batch in (False,True):
        for _ in range(3):model.zero_grad(set_to_none=True);run(batch)
        torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(20):model.zero_grad(set_to_none=True);run(batch)
        torch.cuda.synchronize();timings['batched' if batch else 'serial']=(time.perf_counter()-start)/20
    result=dict(batch_size=16,entity_counts=[len(o['entities']) for o in observations],forward_backward_seconds=timings,speedup=timings['serial']/timings['batched'],
        max_output_error=max_output_error,max_gradient_error=max_gradient_error,passed=True,
        scope='shared encoder only; not end-to-end battle throughput')
    path=Path('runs/layout-exploration-20261116/batched-encoder-audit.json');path.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
