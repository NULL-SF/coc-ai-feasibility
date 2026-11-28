import unittest
from unittest.mock import patch
from training.observation_transport import EpisodeObservationTransport

class EpisodeTransportTest(unittest.TestCase):
    def test_actor_packet_is_reused_for_replay_and_release(self):
        transport=EpisodeObservationTransport();raw={'frame':1};packet={'numeric':True}
        with patch('training.observation_transport.inference_observation',return_value=packet) as pack:
            self.assertIs(transport.prepare(raw),packet)
            self.assertIs(transport.consume(raw),packet)
            pack.assert_called_once_with(raw)
            self.assertFalse(transport.prepared)
            transport.prepare(raw);transport.clear()
            self.assertFalse(transport.prepared)

    def test_replay_only_observations_are_still_packed(self):
        transport=EpisodeObservationTransport();raw={'frame':2}
        with patch('training.observation_transport.inference_observation',return_value={'numeric':True}) as pack:
            self.assertEqual(transport.consume(raw),{'numeric':True})
            pack.assert_called_once_with(raw)

    def test_compaction_keeps_typed_data_and_complete_source(self):
        from training.observation_transport import compact_typed_inference
        raw=dict(typed_entities={'numeric_nodes':3},entity_arrays=dict(types=[1],positions=[[2,3]],features=[4]),items=[5],global_=[6],grid=[7],resources=[8])
        raw['global']=[6]
        compact=compact_typed_inference(raw)
        self.assertIs(compact['typed_entities'],raw['typed_entities'])
        self.assertEqual(set(compact['entity_arrays']),{'types','positions'})
        self.assertNotIn('items',compact)
        self.assertNotIn('global',compact)
        self.assertEqual(raw['items'],[5])
        self.assertIn('features',raw['entity_arrays'])
        self.assertIs(compact['grid'],raw['grid'])
        with self.assertRaises(ValueError):compact_typed_inference({})
