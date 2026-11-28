import unittest,pickle
from copy import deepcopy
import numpy as np
import torch
from training.observation_transport import inference_observation
from training.curriculum import make_task
from training.spatial_draft import DraftBuilder
from training.spatial_models import SharedSpatialPolicy

class ObservationTransportTests(unittest.TestCase):
    def test_all_architectures_unknown_levels_overlaps_empty_and_mixed_batches(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        s,p=make_task(budget=8);a=DraftBuilder(s,p).observation();b=deepcopy(a);b['entities']=[]
        c=deepcopy(a)
        if c['entities']:
            c['entities'] += [deepcopy(c['entities'][0]) for _ in range(12)]
            c['entities'][-1]['level']=None
        original=[a,b,c];packed=[pickle.loads(pickle.dumps(inference_observation(o),protocol=5)) for o in original]
        self.assertIn('entities',a);self.assertNotIn('entities',packed[0])
        self.assertEqual(len(packed[2]['entity_arrays']['types']),len(c['entities']))
        self.assertEqual(packed[1]['entity_arrays']['features'].shape,(0,36))
        for arch in ('baseline','multiscale','entity-relations','grid-attention','grid-entity-cross','hybrid'):
            for stats in (False,True):
                with self.subTest(architecture=arch,public_stats=stats):
                    m=SharedSpatialPolicy(recurrent=False,architecture=arch,public_combat_stats=stats,resource_map_attention=True)
                    ref=m.backbone.forward_batch(original)
                    for inputs in (packed,[packed[0],b,packed[2]]):
                        actual=m.backbone.forward_batch(inputs)
                        for x,y in zip(ref,actual):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
                    for head in (m.draft,m.combat):
                        x=head.act_batch(original,greedy=True);y=head.act_batch(packed,greedy=True)
                        for raw,transported in zip(x,y):
                            self.assertEqual(raw[0],transported[0]);self.assertAlmostEqual(raw[1],transported[1],places=5)
                        lp,value,ent=head.evaluate_batch(original,[r[0] for r in y])
                        torch.testing.assert_close(lp,torch.tensor([r[1] for r in y]),atol=1e-5,rtol=1e-5)

    def test_worker_packed_trajectory_preserves_ppo_update(self):
        import random
        from training.shared_learner import SharedPPOLearner
        torch.set_num_threads(1);torch.manual_seed(103)
        s,p=make_task(budget=8);o=DraftBuilder(s,p).observation()
        m=SharedSpatialPolicy(recurrent=True)
        steps=[];hidden=None
        for i in range(3):
            action,lp,value,hidden=m.combat.act(o,hidden)
            steps.append(dict(observation=o,action=action,log_prob=lp,value=value,
                              ticks=8,reward=1. if i==2 else 0.,terminated=i==2))
        raw=[dict(version=0,combat=steps)]
        packed=deepcopy(raw)
        for step in packed[0]['combat']:
            step['observation']=inference_observation(step['observation'])
        # Match the actual multiprocessing serialization boundary.
        packed=pickle.loads(pickle.dumps(packed,protocol=5))
        clone=deepcopy(m)
        a=SharedPPOLearner(m,epochs=1,minibatch_episodes=1)
        b=SharedPPOLearner(clone,epochs=1,minibatch_episodes=1)
        a.numeric_replay=b.numeric_replay=True
        random.seed(103);x=a.update(raw)
        random.seed(103);y=b.update(packed)
        for name,weight in m.state_dict().items():
            torch.testing.assert_close(weight,clone.state_dict()[name],atol=1e-7,rtol=1e-6)
        self.assertGreater(x['parameter_delta_norm'],0)
        self.assertEqual(x['parameter_delta_norm'],y['parameter_delta_norm'])
