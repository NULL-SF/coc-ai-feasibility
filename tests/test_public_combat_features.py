import math,unittest
import torch
from training.public_combat_features import public_combat_features,NUMERIC,BOOLEAN,FEATURE_SIZE
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import DraftBuilder
from training.curriculum import make_task
from coc_battle.spatial import _footprint,_footprint_values

class PublicCombatFeaturesTests(unittest.TestCase):
    def test_values_unknown_masks_and_levels(self):
        first=public_combat_features(1000008,1);second=public_combat_features(1000008,2)
        index=2*NUMERIC.index('DPS')
        self.assertAlmostEqual(first[index],math.log1p(7)/math.log1p(10000))
        self.assertEqual(first[index+1],1)
        self.assertGreater(second[index],first[index])
        index=2*len(NUMERIC)+2*BOOLEAN.index('AirTargets')
        self.assertEqual(first[index:index+2],(0.,1.))
        for ident,level in [(1000008,None),(1000008,0),(1000008,10000),(999999999,1)]:
            self.assertEqual(public_combat_features(ident,level),(0.,)*FEATURE_SIZE)
    def test_resources_receive_public_stats_and_gradients(self):
        torch.set_num_threads(1)
        scenario,profile=make_task(budget=8);obs=DraftBuilder(scenario,profile).observation()
        model=SharedSpatialPolicy(recurrent=False,public_combat_stats=True)
        outputs=model.draft.act_batch([obs],greedy=True)
        lp,value,entropy=model.draft.evaluate_batch([obs],[outputs[0][0]])
        self.assertAlmostEqual(float(lp.detach()[0]),outputs[0][1],places=4)
        (lp.mean()+value.mean()+entropy.mean()).backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.backbone.public_stats_encoder.parameters() if p.grad is not None),0)
        for row in obs['resources']:
            if row['type_id']:
                self.assertEqual(row['level'],next(r['level'] for r in obs['items'] if r['type_id']==row['type_id']))
        cached=model.backbone.encode_static_draft([obs]);a=model.backbone.forward_batch([obs]);b=model.backbone.forward_batch([obs],static_draft=cached)
        for x,y in zip(a,b):torch.testing.assert_close(x,y)
    def test_footprint_cache_preserves_values_and_independent_lists(self):
        for ident in (1000008,1000013,4000000,999999999):
            for level in (None,1,2,10):
                a=_footprint(ident,level);b=_footprint(ident,level)
                self.assertEqual(a,list(_footprint_values.__wrapped__(ident,level)))
                a[0]=999;self.assertNotEqual(a,b)
