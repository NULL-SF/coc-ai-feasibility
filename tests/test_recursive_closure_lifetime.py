"""Recursive input walks must release their own closures without cyclic GC."""
import gc
import sys
import unittest
import weakref
import torch
from tests.test_v3_architecture import fixture
from training.v3_set_encoder import RecursiveSetEncoder,typed_json
from training.typed_entity_tensorizer import numeric_payload,freeze_draft_payload,pack_nodes,flat_payload,replay_payload
from training.unified_transport import flat_shared_payload


class ClosureLifetimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def assert_released(self,call,name):
        references=[];seen=set()
        def trace(frame,event,arg):
            if event=='call' and frame.f_code.co_name==name:
                function=frame.f_locals.get(name)
                if function is not None and id(function) not in seen:
                    seen.add(id(function));references.append(weakref.ref(function))
        before=gc.isenabled();old_profile=sys.getprofile()
        gc.disable();sys.setprofile(trace)
        try:
            result=call()
            released=all(reference() is None for reference in references)
        finally:
            sys.setprofile(old_profile)
            if before:gc.enable()
        self.assertTrue(references,'No recursive closure captured')
        self.assertTrue(released,name+' retained itself')
        return result

    def test_all_recursive_transport_and_encoder_walks_release_immediately(self):
        payload=fixture()['typed_entities']
        payload=dict(payload,operations=[])
        numeric=self.assert_released(lambda:numeric_payload(payload),'convert')
        frozen=self.assert_released(lambda:freeze_draft_payload(payload,{}),'freeze')
        packed=self.assert_released(lambda:pack_nodes(frozen['entities']),'visit')
        self.assertEqual(len(packed['roots']),len(payload['entities']))
        flat=self.assert_released(lambda:flat_payload(numeric),'visit')
        shared=self.assert_released(lambda:flat_shared_payload(frozen),'visit')
        restored=self.assert_released(lambda:replay_payload(flat,{}),'restore')
        self.assertEqual(len(restored['entities']),len(payload['entities']))
        self.assertEqual(len(shared['entities']),len(payload['entities']))
        json_roots=self.assert_released(lambda:typed_json(frozen['entities']),'convert')
        encoder=RecursiveSetEncoder(width=32,feedforward=64)
        graph=self.assert_released(lambda:encoder.pack(json_roots),'visit')
        self.assertEqual(len(graph['indices']),len(payload['entities']))
