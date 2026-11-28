import pickle,unittest
import numpy as np
from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from training.typed_entity_tensorizer import numeric_payload,flat_payload,pack_nodes
from training.typed_delta_transport import DeltaEncoder,DeltaDecoder,RawDeltaEncoder

class TypedDeltaTransportTests(unittest.TestCase):
    def test_exact_arrays_dynamic_changes_shared_children_and_repeated_slots(self):
        sender=DeltaEncoder();receiver=DeltaDecoder()
        for health in [100,100,80,0,100]:
            child=node(1000008,role='Weapon',attributes=[attr('Damage',99)])
            root=node(1000008,'building',attributes=[attr('hp',health),attr('max_hp',None)],children=[child,child])
            source=flat_payload(numeric_payload(dict(entities=[root,root],resources=[child],operations=[child,root],context=node())))
            packet=sender.encode(source);out=receiver.decode(pickle.loads(pickle.dumps(packet,protocol=5)))
            before=pack_nodes(list(source['entities'])+list(source['operations']));after=pack_nodes(out['entities']+out['operations'])
            for key in before:
                if key=='schedule':
                    for a,b in zip(before[key],after[key]):
                        for aa,bb in zip(a,b):np.testing.assert_array_equal(aa,bb)
                else:np.testing.assert_array_equal(before[key],after[key])
            if health==80:self.assertEqual(len(packet['new']),1)
        empty=sender.encode(source);self.assertFalse(empty['new'])
        with self.assertRaises(KeyError):DeltaDecoder().decode(empty)
        # A new episode always starts with a complete dictionary.
        fresh=DeltaEncoder().encode(source);self.assertTrue(fresh['new']);DeltaDecoder().decode(fresh)

    def test_direct_raw_encoding_matches_full_numeric_path(self):
        direct=RawDeltaEncoder();reference=DeltaEncoder();a=DeltaDecoder();b=DeltaDecoder()
        for health in [100,100,80,0]:
            child=node(1000008,role='Weapon',attributes=[attr('Damage',99)])
            root=node(1000008,'building',attributes=[attr('hp',health)],children=[child,child])
            raw=dict(entities=[root,root],resources=[child],operations=[child,root],context=node())
            first=reference.encode(flat_payload(numeric_payload(raw)));second=direct.encode(raw)
            aa=a.decode(pickle.loads(pickle.dumps(first,protocol=5)));bb=b.decode(pickle.loads(pickle.dumps(second,protocol=5)))
            for key in ('entities','resources','operations'):
                self.assertEqual([n.digest for n in aa[key]],[n.digest for n in bb[key]])
                x=pack_nodes(aa[key]);y=pack_nodes(bb[key])
                for field in x:
                    if field=='schedule':
                        for xx,yy in zip(x[field],y[field]):
                            for xxx,yyy in zip(xx,yy):np.testing.assert_array_equal(xxx,yyy)
                    else:np.testing.assert_array_equal(x[field],y[field])
