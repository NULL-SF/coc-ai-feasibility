"""OOM recovery must discard partial gradients and replay every weighted sample."""
import unittest
import torch
from training.unified_learner import UnifiedGRPOLearner


class FailBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):return x.clone()
    @staticmethod
    def backward(ctx,gradient):raise torch.cuda.OutOfMemoryError('injected backward allocation failure')


class TinyPolicy(torch.nn.Module):
    def __init__(self,fail=None):
        super().__init__();self.backbone=torch.nn.Linear(1,1,bias=False)
        self.backbone.weight.data.fill_(.01)
        self.fail=fail;self.calls=[];self.clears=0
    @property
    def device(self):return self.backbone.weight.device
    def batch_slices(self,observations,training=False):
        for i in range(0,len(observations),4):yield i,min(i+4,len(observations))
    def evaluate_batch(self,observations,actions):
        self.calls.append(list(observations))
        x=torch.tensor(observations,dtype=torch.float32)[:,None]
        lp=self.backbone(x).flatten()
        if self.fail=='always':raise torch.cuda.OutOfMemoryError('injected minimum-size failure')
        if self.fail and len(self.calls)==2:
            if self.fail=='forward':raise torch.cuda.OutOfMemoryError('injected forward allocation failure')
            if self.fail=='other':raise RuntimeError('unrelated failure')
            lp=FailBackward.apply(lp)
        return lp,lp*0,lp*.2
    def input_tensor(self,key,values,dtype):return torch.tensor(values,dtype=dtype)
    def begin_training_inputs(self):pass
    def end_training_inputs(self):self.clears+=1;return {}


def records(model):
    result=[]
    for i in range(8):
        x=float(i+1);old=float(model.backbone.weight.detach().flatten()[0]*x)
        result.append((dict(observation=x,action=None,log_prob=old),float(i-3),1/(i+2)))
    return result


class OOMRetryTests(unittest.TestCase):
    def test_forward_and_backward_retry_match_full_objective_and_adam(self):
        for failure in ['forward','backward']:
            with self.subTest(failure=failure):
                reference=TinyPolicy();actual=TinyPolicy(failure)
                a=UnifiedGRPOLearner(reference,window=8);b=UnifiedGRPOLearner(actual,window=8)
                expected=a._shard(reference,records(reference),0);result=b._shard(actual,records(actual),0)
                self.assertEqual(result['count'],8);self.assertEqual(result['oom_retries'],1)
                self.assertEqual(result['microbatch_size'],2);self.assertEqual(actual.clears,1)
                self.assertEqual([x for c in actual.calls[2:] for x in c],list(map(float,range(1,9))))
                self.assertAlmostEqual(result['loss'],expected['loss'],places=6)
                torch.testing.assert_close(actual.backbone.weight.grad,reference.backbone.weight.grad)
                a.optimizer.step();b.optimizer.step()
                torch.testing.assert_close(actual.backbone.weight,reference.backbone.weight)
                before=len(actual.calls);b._shard(actual,records(actual),0)
                self.assertTrue(all(len(c)<=2 for c in actual.calls[before:]))

    def test_unrelated_errors_are_not_retried(self):
        model=TinyPolicy('other');learner=UnifiedGRPOLearner(model,window=8)
        with self.assertRaisesRegex(RuntimeError,'unrelated failure'):learner._shard(model,records(model),0)
        self.assertEqual(model.clears,0)

    def test_single_sample_oom_stops_without_partial_gradient(self):
        model=TinyPolicy('always');learner=UnifiedGRPOLearner(model,window=8)
        with self.assertRaises(torch.cuda.OutOfMemoryError):learner._shard(model,records(model),0)
        self.assertEqual([len(x) for x in model.calls],[4,2,1])
        self.assertIsNone(model.backbone.weight.grad)


if __name__=='__main__':unittest.main()
