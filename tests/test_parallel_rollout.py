"""Batching preserves masked action distributions and independent recurrent state."""
from copy import deepcopy
import unittest
from concurrent.futures import ThreadPoolExecutor
import torch
from training.spatial_models import SharedSpatialPolicy
from training.parallel_rollout import BatchedActor
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver,native_actions

@unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
class ParallelInferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(83);torch.backends.cudnn.allow_tf32=False
        s,p=make_task()
        frame=dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)])
        self.obs=SpatialObserver(s,p).build(frame,dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
    def test_greedy_batch_matches_individual_and_logprob_replay(self):
        for recurrent in (False,True):
            model=SharedSpatialPolicy(recurrent=recurrent).cuda().combat
            observations=[deepcopy(self.obs) for _ in range(4)]
            observations[0]['resources']=observations[0]['resources'][:1]
            observations[1]['entities']=[];observations[1]['items']=[]
            hidden=[None,torch.randn(1,256,device='cuda'),None,torch.randn(1,256,device='cuda')]
            batch=model.act_batch(observations,hidden,greedy=True)
            for obs,h,(action,lp,value,next_hidden) in zip(observations,hidden,batch):
                expected=model.act(obs,h,greedy=True)
                self.assertEqual(action,expected[0]);self.assertAlmostEqual(lp,expected[1],places=4)
                self.assertAlmostEqual(value,expected[2],places=4)
                torch.testing.assert_close(next_hidden,expected[3],atol=2e-5,rtol=2e-4)
                replay=model.evaluate(obs,action,h)
                self.assertAlmostEqual(lp,float(replay[0].detach()),places=4)
                native_actions(obs,action)
    def test_greedy_inference_rejects_nonfinite_output_without_cuda_validation(self):
        model=SharedSpatialPolicy(recurrent=False).cuda().combat
        with torch.no_grad():model.resource_head[-1].bias.fill_(float('nan'))
        with self.assertRaises(FloatingPointError):model.act_batch([self.obs],greedy=True)

    def test_batched_ppo_matches_scalar_losses_and_gradients(self):
        model=SharedSpatialPolicy(recurrent=False).cuda().combat
        observations=[deepcopy(self.obs) for _ in range(4)]
        observations[0]['resources']=observations[0]['resources'][:1]
        observations[1]['entities']=[]
        actions=[model.act(o)[0] for o in observations]
        reference=[model.evaluate(o,a) for o,a in zip(observations,actions)]
        weights=torch.tensor([.7,-.2,.9,.3],device='cuda')
        scalar=sum(weights[i]*(lp+value*.2-entropy*.003) for i,(lp,value,entropy,hidden) in enumerate(reference))
        scalar.backward()
        parameters=list(model.backbone.parameters())+list(model.parameters())
        gradients=[p.grad.clone() if p.grad is not None else None for p in parameters]
        for p in parameters:p.grad=None
        logp,values,entropy=model.evaluate_batch(observations,actions)
        for i,(lp,v,e,h) in enumerate(reference):
            torch.testing.assert_close(logp[i],lp,atol=2e-5,rtol=2e-4)
            torch.testing.assert_close(values[i],v,atol=2e-5,rtol=2e-4)
            torch.testing.assert_close(entropy[i],e,atol=2e-5,rtol=2e-4)
        (weights*(logp+values*.2-entropy*.003)).sum().backward()
        for p,g in zip(parameters,gradients):
            if g is not None:torch.testing.assert_close(p.grad,g,atol=2e-5,rtol=2e-3)
    def test_larger_backbones_support_masked_actions_and_gradients(self):
        for width in (128,256):
            model=SharedSpatialPolicy(recurrent=False,map_channels=width,residual_blocks=4).cuda()
            outputs=model.combat.act_batch([self.obs,self.obs])
            action,lp,value,hidden=outputs[0];native_actions(self.obs,action)
            replay,v,entropy,_=model.combat.evaluate(self.obs,action)
            self.assertAlmostEqual(lp,float(replay.detach()),places=4)
            (replay+v-entropy*.003).backward()
            self.assertIsNotNone(model.backbone.map_encoder[0].weight.grad)
    def test_near_full_army_prior_finishes_valid_plan(self):
        from training.spatial_draft import sample_plan
        from coc_battle import validate_army_plan
        s,p=make_task(budget=6)
        model=SharedSpatialPolicy(recurrent=False).cuda()
        plan,steps=sample_plan(model.draft,s,p,minimum_army_fraction=.95)
        validate_army_plan(plan,p)
        used=sum(row['count']*next(o['housing'] for o in p['army'] if o['type_id']==row['type_id']) for row in plan['army'])
        self.assertGreaterEqual(used,.95*p['capacities']['army_housing'])
        self.assertTrue(steps[-1]['terminated'])
    def test_queue_batches_concurrent_requests_and_propagates_failure(self):
        actor=BatchedActor(SharedSpatialPolicy(recurrent=False).cuda().combat,wait_seconds=.02)
        try:
            with ThreadPoolExecutor(max_workers=8) as executor:
                outputs=list(executor.map(lambda _:actor.act(self.obs),range(8)))
            self.assertEqual(actor.calls,8);self.assertGreater(actor.max_observed_batch,1)
            for action,lp,value,hidden in outputs:native_actions(self.obs,action)
            bad=deepcopy(self.obs);bad['resources']=[]
            with self.assertRaises(ValueError):actor.act(bad)
        finally:actor.close()

if __name__=='__main__':unittest.main()
