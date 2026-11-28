import unittest,pickle,io
from copy import deepcopy
from contextlib import redirect_stderr
import torch
from training.unified_transport import prepare,restore,RAW_NUMERIC_LAYOUT
from training.unified_run import build_model,parse_arguments
from training.raw_numeric_entity_encoder import RawNumericInputCache
from tests.test_v3_uniform_initialization import two_choices
from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from training.typed_entity_tensorizer import AttributeSlice

class WorkerRawInputsTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def model(self):return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token','--v2-raw-numeric-details','--v2-control-details']))
 def width(self,n):return (n.arrays.table if isinstance(n.arrays,AttributeSlice) else n.arrays)[1].shape[1]
 def test_wire_roundtrip_preserves_nonzero_features_and_rng(self):
  m=self.model();o=two_choices('battle');before=pickle.dumps(o,protocol=5);rng=torch.get_rng_state().clone();ready=restore(pickle.loads(pickle.dumps(prepare(o,{},wire=True,raw_numeric_inputs=True),protocol=5)),{})
  self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertEqual(before,pickle.dumps(o,protocol=5));self.assertEqual(ready['typed_entities']['raw_numeric_layout'],RAW_NUMERIC_LAYOUT)
  with torch.no_grad():m.backbone.typed_encoder.numbers[0].weight[:,1:].normal_(std=.02)
  a,_=m.memory_batch([o]);b,_=m.memory_batch([ready]);torch.testing.assert_close(a,b,atol=0,rtol=0)
 def test_mixed_layouts_share_semantics_without_interning_wrong_arrays(self):
  o=two_choices('battle');memo={};old=restore(prepare(o,{},wire=True),memo);new=restore(prepare(o,{},wire=True,raw_numeric_inputs=True),memo)
  self.assertEqual(self.width(old['typed_entities']['context']),1);self.assertEqual(self.width(new['typed_entities']['context']),4)
  m=self.model()
  with torch.no_grad():m.backbone.typed_encoder.numbers[0].weight[:,1:].normal_(std=.02)
  memory,_=m.memory_batch([old,new]);torch.testing.assert_close(memory[0],memory[1],atol=0,rtol=0)
 def test_null_vector_and_shared_field_records_are_kept(self):
  o=two_choices('battle');o['typed_entities']['context']=node(kind='context',attributes=[attr('hp_fraction',None,status='known'),attr('Damage',[3.,0.,-5.])])
  a=prepare(o,{},wire=True);b=prepare(o,{},wire=True,raw_numeric_inputs=True);a=restore(a,{});b=restore(b,{})
  self.assertEqual(self.width(b['typed_entities']['context']),4)
  m=self.model()
  with torch.no_grad():m.backbone.typed_encoder.numbers[0].weight[:,1:].normal_(std=.02)
  x=m.backbone.typed_encoder([a['typed_entities']['context']]);y=m.backbone.typed_encoder([b['typed_entities']['context']]);torch.testing.assert_close(x,y,atol=0,rtol=0)
 def test_prepared_frame_not_retained_in_persistent_parent_cache(self):
  ready=restore(prepare(two_choices('battle'),{},wire=True,raw_numeric_inputs=True),{})
  cache=RawNumericInputCache();parent=node(children=[ready['typed_entities']['context']]);result=cache.prepare([parent]);self.assertEqual(self.width(result[0]),4);self.assertEqual(len(cache._raw_nodes),0);self.assertEqual(cache._raw_bytes,0)
 def test_cli_requires_compatible_consumer(self):
  with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(['--output','unused','--prepare-raw-inputs'])
  args=parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token','--v2-raw-numeric-details','--prepare-raw-inputs']);self.assertTrue(args.prepare_raw_inputs)
