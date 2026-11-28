"""Equivalence against the frozen pre-optimization implementation."""
import unittest,pickle
import numpy as np
from copy import deepcopy
import torch
from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr,type_vocabulary
from training.typed_entity_encoder import TypedEntityEncoder
from training.typed_entity_tensorizer import numeric_payload,attribute_arrays,flat_payload,FlatRoots,pack_nodes,replay_payload
from reference_typed_entity_encoder import TypedEntityEncoder as ReferenceEncoder

class TypedOptimizationTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(101)

    def roots(self):
        child=node(1000008,role='Weapon',attributes=[attr('Damage',99),attr('AttackRange',12),attr('SpawnDuration',[0,2,4])])
        same=deepcopy(child)
        return [node(1000008,'building',attributes=[attr('x',.1,normalized=True),attr('hp',1000),attr('team',category='team:enemy')],children=[child,child]),
                node(1000008,'building',attributes=[attr('x',.3,normalized=True),attr('hp',0),attr('max_hp',None)],children=[same]),
                node(attributes=[attr('Damage',None,status='not_applicable')]),node(),deepcopy(child)]

    def pair(self,device):
        a=ReferenceEncoder(len(type_vocabulary())+1).to(device);b=TypedEntityEncoder(len(type_vocabulary())+1).to(device);b.load_state_dict(a.state_dict());return a,b

    def test_forward_gradients_multiplicity_and_parameter_update(self):
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            a,b=self.pair(device);roots=self.roots();weight=torch.randn(len(roots),64,device=device)
            for update in range(2):
                a.zero_grad();b.zero_grad();x=a(roots);y=b(roots)
                torch.testing.assert_close(x,y,atol=3e-6,rtol=3e-6)
                (x*weight).sum().backward();(y*weight).sum().backward()
                ga=[];gb=[]
                for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
                    self.assertEqual(p.grad is None,q.grad is None,name)
                    if p.grad is not None:ga.append(p.grad.flatten());gb.append(q.grad.flatten())
                ga=torch.cat(ga);gb=torch.cat(gb)
                self.assertLess(((ga-gb).norm()/ga.norm()).item(),3e-5)
                with torch.no_grad():
                    for p,q in zip(a.parameters(),b.parameters()):
                        if p.grad is not None:p.add_(p.grad,alpha=-1e-5);q.add_(q.grad,alpha=-1e-5)

    def test_mutations_and_numeric_ipc_snapshot(self):
        a,b=self.pair('cpu');roots=self.roots()
        payload=dict(entities=roots,resources=[roots[0]],operations=[roots[0],roots[0]],context=roots[-1])
        packed=numeric_payload(payload);roundtrip=pickle.loads(pickle.dumps(packed,protocol=5))
        torch.testing.assert_close(a(roots),b(roundtrip['entities']),atol=3e-6,rtol=3e-6)
        # Old packet is a snapshot; modifying raw dictionaries creates a new packet.
        old=b(roots).detach().clone();roots[0]['attributes'][1]['value']=.05
        roots[0]['configuration'][0]['attributes'][2]['value'][1]=.8
        changed=b(roots);self.assertGreater((old-changed).abs().max().item(),1e-7)
        torch.testing.assert_close(a(roots),changed,atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(b(roundtrip['entities']),old,atol=3e-6,rtol=3e-6)
        self.assertGreater(attribute_arrays.cache_info().hits,0)

    def test_inference_cache_parameter_updates_and_autograd_bypass(self):
        a,b=self.pair('cpu');roots=self.roots()
        packet=numeric_payload(dict(entities=roots,resources=[],operations=[],context=node()))['entities']
        with torch.no_grad():
            initial=b(packet);again=b(packet)
            torch.testing.assert_close(initial,again,atol=0,rtol=0)
        self.assertGreater(len(b._root_cache),0)
        optimizer=torch.optim.Adam(b.parameters(),lr=1e-4)
        b(packet).square().mean().backward()
        self.assertGreater(b.keys.weight.grad.abs().sum().item(),0)
        optimizer.step();a.load_state_dict(b.state_dict())
        with torch.no_grad():torch.testing.assert_close(a(roots),b(packet),atol=3e-6,rtol=3e-6)
        # Loading weights invalidates inference state too; it is not a checkpoint buffer.
        b.load_state_dict(a.state_dict())
        with torch.no_grad():torch.testing.assert_close(a(roots),b(packet),atol=3e-6,rtol=3e-6)
        self.assertTrue(all('cache' not in k for k in b.state_dict()))

    def test_inference_cache_capacity_and_collision_guard(self):
        _,b=self.pair('cpu')
        roots=[node(attributes=[attr('x',i/5000,normalized=True)]) for i in range(4100)]
        packet=numeric_payload(dict(entities=roots,resources=[],operations=[],context=node()))['entities']
        with torch.no_grad():
            values=b(packet);repeated=b([packet[0],packet[-1]])
            torch.testing.assert_close(repeated,values[[0,-1]],atol=3e-6,rtol=3e-6)
            self.assertLessEqual(len(b._root_cache),4096)
            changed=packet[0]._replace(digest=packet[-1].digest)
            with self.assertRaises(ValueError):b([changed])

    def test_empty_attributes_unknown_and_cycles(self):
        a,b=self.pair('cpu');roots=[node(),node(attributes=[attr('Damage',None)]),node(attributes=[attr('Damage',0)])]
        torch.testing.assert_close(a(roots),b(roots),atol=3e-6,rtol=3e-6)
        self.assertEqual(tuple(b([]).shape),(0,64))
        cyclic=node();cyclic['configuration'].append(cyclic)
        with self.assertRaises(ValueError):b([cyclic])

    def test_flat_wire_roundtrip_output_gradient_and_cache(self):
        roots=self.roots();payload=dict(entities=roots,resources=[roots[0]],operations=[roots[0],roots[0]],context=roots[-1])
        nested=numeric_payload(payload);flat=flat_payload(nested)
        self.assertIsInstance(flat['entities'],FlatRoots)
        flat=pickle.loads(pickle.dumps(flat,protocol=5))
        self.assertIs(flat['entities'].graph,flat['resources'].graph)
        self.assertEqual(len(flat['entities'].graph.cache),0)
        memo={}
        replay=replay_payload(flat,memo)
        replay_again=replay_payload(pickle.loads(pickle.dumps(flat,protocol=5)),memo)
        self.assertIs(replay['entities'][0],replay_again['entities'][0])
        self.assertEqual(replay['numeric_nodes'],3)
        self.assertEqual(len(replay['operations']),2)
        packed_before=pack_nodes(nested['entities']);packed_after=pack_nodes(replay['entities'])
        for key in packed_before:
            if key=='schedule':
                for first,second in zip(packed_before[key],packed_after[key]):
                    for a,b in zip(first,second):np.testing.assert_array_equal(a,b)
            else:np.testing.assert_array_equal(packed_before[key],packed_after[key])
        for device in ['cpu']+(['cuda:0'] if torch.cuda.is_available() else []):
            _,model=self.pair(device)
            weight=torch.randn(len(roots),64,device=device)
            a=model(nested['entities']);(a*weight).sum().backward()
            grads=[p.grad.clone() if p.grad is not None else None for p in model.parameters()]
            model.zero_grad();b=model(flat['entities']);(b*weight).sum().backward()
            torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-6)
            for before,p in zip(grads,model.parameters()):
                if before is not None:torch.testing.assert_close(before,p.grad,atol=3e-5,rtol=3e-5)
            with torch.no_grad():
                torch.testing.assert_close(model(flat['entities']),model(nested['entities']),atol=3e-6,rtol=3e-6)
            # Lazy receiver views are deliberately excluded from a later pickle.
            again=pickle.loads(pickle.dumps(flat,protocol=5))
            self.assertEqual(len(again['entities'].graph.cache),0)

if __name__=='__main__':unittest.main()
