import unittest

from training.curriculum import make_task
from training.layout_tasks import reinforced_attack_profile
from training.spatial_draft import DraftBuilder


class SingleSiegeDraftTest(unittest.TestCase):
    def test_own_and_donated_machines_share_one_slot(self):
        for first_group in ('army', 'reinforcements'):
            with self.subTest(first_group=first_group):
                scenario, _ = make_task()
                scenario['policy_entity_set_draft'] = True
                builder = DraftBuilder(scenario, reinforced_attack_profile(13))
                before = builder.observation()
                candidates = [(i, r) for i, r in enumerate(before['resources'])
                              if r['kind'] == 'siege']
                self.assertEqual({r['draft_group'] for _, r in candidates},
                                 {'army', 'reinforcements'})
                for _, resource in candidates:
                    self.assertEqual(resource['count_mask'], [True, False, False, False])
                index = next(i for i, r in candidates if r['draft_group'] == first_group)
                builder.apply(before, dict(resource=index, count_index=0))
                after = builder.observation()
                self.assertFalse(any(r['kind'] == 'siege' for r in after['resources']))
                self.assertTrue(any(r['draft_group'] == 'army' for r in after['resources']))
                self.assertTrue(any(r['draft_group'] == 'reinforcements' for r in after['resources']))
                self.assertEqual(len(after['resources']), len(after['typed_entities']['operations']))


if __name__ == '__main__':
    unittest.main()
