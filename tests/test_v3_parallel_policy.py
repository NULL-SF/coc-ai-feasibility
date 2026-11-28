"""Behavior contracts for candidate-aligned parallel business heads, CPU only."""
from copy import deepcopy
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from coc_battle.unified_actions import PROTOCOL,OPERATIONS,leaf,token,resolve,command
from coc_battle.v3_positions import ENCODING,tile_mask,offset_masks,legal
from training.unified_policy import policy_from_manifest
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from training.unified_parallel_policy import UnifiedParallelPolicy,ParallelChoiceHead
from training.unified_learner import UnifiedGRPOLearner
from training.unified_transport import prepare,restore
from tests.test_v3_architecture import fixture


def action_for(observation,index,quantity=1):
    spec=observation['legal_actions'][index]
    position=dict(cell=0,offset_x=0,offset_y=0)
    if spec['field_active']['position']:
        mask=spec['position_mask'];cell=int(np.flatnonzero(tile_mask(mask))[0])
        x=int(np.flatnonzero(offset_masks(mask,cell))[0]);y=int(np.flatnonzero(offset_masks(mask,cell,x))[0])
        position=dict(cell=cell,offset_x=x,offset_y=y)
    return dict(protocol=PROTOCOL,position_encoding=ENCODING,
                choices=[dict(field=t['field'],value=t['value']) for t in spec['choices']],
                quantity=quantity,position=position,field_active=dict(spec['field_active']))


def rich_observation():
    observation=fixture();mask=np.zeros((100,100),bool);mask[0,0]=True;mask[1,1]=True;mask[99,99]=True
    resource=observation['typed_entities']['resources'][0]
    recalled=node(kind='resource',attributes=[attr('remaining_count',1)],
                  children=[node(28000000,'unit',attributes=[attr('hp',100)])])
    observation['typed_entities']['resources'].append(recalled)
    observation['legal_actions']=[
        leaf('deploy_troop',[token('source',source),token('resource',4000000,resource)],
             maximum=maximum,quantity=True,spatial=True,position_mask=mask,data=4000000,source=source)
        for source,maximum in [('army',3),('donated',2)]]
    observation['legal_actions'] += [
        leaf('redeploy_recalled',[token('source',source),token('group',group,recalled)],
             spatial=True,position_mask=mask,source=source,group_index=group)
        for source,group in [('army',7),('army',99),('donated',7)]]
    observation['legal_actions'].append(leaf('wait',maximum=9,quantity=True))
    return observation


class ParallelPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)
        self.config=UnifiedV3Config(encoder_layers=1,decoder_layers=1,feedforward=256,recursive_encoder='gated',
            spatial_grid_size=10,attribute_encoding='typed',spatial_pooling='weighted',frontend_sharing='shared')
        self.model=UnifiedParallelPolicy(self.config)
        self.observation=rich_observation()

    def test_all_candidates_share_one_decoder_before_choice(self):
        model=self.model;observation=self.observation;events=[];decoder_shapes=[]
        def decoded(module,args,result):
            events.append('decoder');decoder_shapes.append(tuple(args[0].shape))
        hooks=[model.decoder.register_forward_hook(decoded),
               model.choice_head.register_forward_hook(lambda *args:events.append('choice_logits')),
               model.quantity_head.query.register_forward_hook(lambda *args:events.append('quantity_logits')),
               model.position_head.query.register_forward_hook(lambda *args:events.append('position_logits')),
               model.position_head.offset_y.register_forward_hook(lambda module,args,result:events.append(('offset_y_rows',len(result))))]
        original=model.sample_indices
        def draw(logits,**kwargs):
            if logits.shape==torch.Size([1,len(observation['legal_actions'])]):events.append('choice_draw')
            return original(logits,**kwargs)
        try:
            with patch.object(model,'sample_indices',side_effect=draw),patch.object(model.backbone.shared_encoder,'encode_mixed',wraps=model.backbone.shared_encoder.encode_mixed) as encode:
                model.act(observation,greedy=True)
            self.assertEqual(encode.call_count,1)
        finally:
            for hook in hooks:hook.remove()
        self.assertEqual(decoder_shapes,[(1,len(observation['legal_actions']),128)])
        self.assertLess(events.index('quantity_logits'),events.index('choice_draw'))
        self.assertLess(events.index('position_logits'),events.index('choice_draw'))
        self.assertLess(events.index(('offset_y_rows',5)),events.index('choice_draw'))

    def test_quantity_change_does_not_change_position_distribution(self):
        first=action_for(self.observation,0,1);second=deepcopy(first);second['quantity']=3
        position=[];predictions=[];original=self.model._position_predictions
        def capture(pred,*args):
            predictions.append({name:pred[name].detach().clone() for name in ('choice','quantity','position')})
            result=original(pred,*args);position.append(tuple(t.detach().clone() for t in result));return result
        with patch.object(self.model,'_position_predictions',side_effect=capture):
            self.model.evaluate_batch([self.observation],[first])
            self.model.evaluate_batch([self.observation],[second])
        for name in predictions[0]:torch.testing.assert_close(predictions[0][name],predictions[1][name])
        for a,b in zip(position[0],position[1]):torch.testing.assert_close(a,b)

    def test_quantity_mask_and_inactive_fields_are_not_clamped_or_scored(self):
        model=self.model;o=self.observation
        with torch.no_grad():pred=model.parallel_predictions([o])
        self.assertTrue(torch.isneginf(pred['quantity'][0,3:]).all())
        self.assertTrue(torch.isneginf(pred['quantity'][1,2:]).all())
        for quantity in (0,4,100):
            with self.assertRaisesRegex(ValueError,'quantity'):
                model.evaluate_batch([o],[action_for(o,0,quantity)])
        recall=action_for(o,2);ignored=deepcopy(recall);ignored['quantity']=12345
        a=model.evaluate_batch([o],[recall]);b=model.evaluate_batch([o],[ignored])
        torch.testing.assert_close(a[0],b[0]);torch.testing.assert_close(a[2],b[2])
        wait=action_for(o,5,4);ignored=deepcopy(wait);ignored['position']=dict(cell=-1,offset_x=-10,offset_y=9999)
        a=model.evaluate_batch([o],[wait]);b=model.evaluate_batch([o],[ignored])
        torch.testing.assert_close(a[0],b[0]);torch.testing.assert_close(a[2],b[2])
        model.zero_grad(set_to_none=True);(-b[0].mean()-.003*b[2].mean()).backward()
        self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in model.position_head.parameters()))

    def test_diagonal_subtile_mask_never_crosses_quadrants(self):
        o=deepcopy(self.observation);o['legal_actions']=o['legal_actions'][:1]
        mask=np.zeros((100,100),bool);mask[0,0]=mask[1,1]=True;o['legal_actions'][0]['position_mask']=mask
        actions=self.model.act_batch([o]*12,generators=[torch.Generator().manual_seed(100+i) for i in range(12)])
        for action,*_ in actions:
            self.assertTrue(legal(mask,action['position'],ENCODING))
            self.assertEqual(action['position']['offset_x']//256,action['position']['offset_y']//256)
        crossed=action_for(o,0);crossed['position']['offset_y']=300
        with self.assertRaisesRegex(ValueError,'position'):self.model.evaluate_batch([o],[crossed])

    def test_wait_encodes_and_exports_actual_native_tick_quantity(self):
        seen=[]
        hook=self.model.quantity_head.values.register_forward_pre_hook(lambda module,args:seen.append(args[0].detach().clone()))
        try:self.model.quantity_head.embeddings(torch.tensor([1,2,9]),9,True)
        finally:hook.remove()
        features=seen[0];ticks=torch.tensor([1.,2.,9.])
        torch.testing.assert_close(features[:,0]*2048,ticks)
        torch.testing.assert_close(features[:,1],torch.log1p(ticks)/math.log(2049))
        torch.testing.assert_close(features[:,2],ticks/9)
        o=deepcopy(self.observation);o['legal_actions']=o['legal_actions'][-1:]
        output=self.model.act(o,generator=torch.Generator().manual_seed(21))[0]
        self.assertIn(output['quantity'],range(1,10))
        self.assertNotIn('wait_durations',resolve(o,output)['execution'])
        self.assertTrue(torch.isfinite(self.model.evaluate_batch([o],[action_for(o,0,9)])[0]).all())

    def test_source_and_recall_group_identity_survive_choice_and_execution(self):
        o=self.observation
        with torch.no_grad():pred=self.model.parallel_predictions([o])
        self.assertFalse(torch.allclose(pred['contexts'][0],pred['contexts'][1]))
        # Arbitrary recall association IDs are not numeric model features.
        torch.testing.assert_close(pred['contexts'][2],pred['contexts'][3],atol=1e-5,rtol=1e-5)
        for index in range(5):
            action=action_for(o,index);spec=resolve(o,action)
            self.assertIs(spec,o['legal_actions'][index])
            executed=command(o,action)[0]
            self.assertEqual(executed['source'],spec['execution']['source'])
            if index>=2:self.assertEqual(executed['group_index'],spec['execution']['group_index'])
            self.assertTrue(torch.isfinite(self.model.evaluate_batch([o],[action])[0]).all())

    def test_raw_numeric_flat_transport_and_replay_log_probability(self):
        raw=self.observation;numeric=prepare(deepcopy(raw),{});flat=prepare(deepcopy(raw),{},wire=True)
        restored=restore(flat,{})
        observations=[raw,numeric,flat,restored]
        sampled=self.model.act_batch(observations,greedy=True)
        self.assertTrue(all(row[0]==sampled[0][0] for row in sampled))
        lp,_,ent=self.model.evaluate_batch(observations,[row[0] for row in sampled])
        torch.testing.assert_close(lp.detach(),torch.tensor([row[1] for row in sampled]),atol=1e-4,rtol=1e-5)
        torch.testing.assert_close(lp,lp[0].expand_as(lp),atol=1e-4,rtol=1e-5)
        self.assertTrue(torch.isfinite(ent).all())

    def test_episode_rng_is_independent_of_other_batch_members(self):
        first=self.observation;second=deepcopy(first);second['legal_actions']=second['legal_actions'][:2]
        single_gens=[torch.Generator().manual_seed(91),torch.Generator().manual_seed(94)]
        batch_gens=[torch.Generator().manual_seed(91),torch.Generator().manual_seed(94)]
        for _ in range(3):
            singles=[self.model.act(o,generator=g) for o,g in zip((first,second),single_gens)]
            batch=self.model.act_batch([first,second],generators=batch_gens)
            for expected,actual in zip(singles,batch):
                self.assertEqual(expected[0],actual[0])
                self.assertAlmostEqual(expected[1],actual[1],places=4)
            for a,b in zip(single_gens,batch_gens):self.assertTrue(torch.equal(a.get_state(),b.get_state()))

    def test_real_spatial_sampling_groups_multinomial_calls_by_episode(self):
        first=self.observation;second=deepcopy(first);second['legal_actions']=second['legal_actions'][:2]
        generators=[torch.Generator().manual_seed(91),torch.Generator().manual_seed(94)]
        original=self.model.sample_indices;calls=[]
        def sample(logits,**kwargs):
            with patch('torch.multinomial',wraps=torch.multinomial) as multinomial:
                result=original(logits,**kwargs)
            calls.append((tuple(logits.shape),multinomial.call_count))
            return result
        with patch.object(self.model,'sample_indices',side_effect=sample):
            sampled=self.model.act_batch([first,second],generators=generators)
        # Five and two spatial candidates share their episode's generator.
        # Cell, x and y each use two multinomial calls, rather than seven.
        self.assertEqual(calls[:3],[((7,2500),2),((7,512),2),((7,512),2)])
        for observation,result in zip((first,second),sampled):resolve(observation,result[0])

    def test_grouped_sampler_preserves_sizes_masks_and_categorical_scores(self):
        logits=torch.tensor([[0.,1.,20.,20.,20.,20.,20.],
                             [1.,0.,2.,-torch.inf,20.,20.,20.],
                             [0.,2.,-torch.inf,20.,20.,20.,20.],
                             [0.,1.,2.,3.,-torch.inf,2.,1.],
                             [2.,0.,20.,20.,20.,20.,20.]])
        sizes=[2,4,3,7,2]
        first=torch.Generator().manual_seed(17);second=torch.Generator().manual_seed(18)
        third=torch.Generator().manual_seed(19);generators=[first,first,second,third,third]
        with patch('torch.multinomial',wraps=torch.multinomial) as multinomial:
            actual=UnifiedParallelPolicy.sample_indices(logits,sizes=sizes,generators=generators)
        # Differing supports remain separate even if the generator is shared;
        # rows have deliberately large, unmasked logits outside their sizes.
        self.assertEqual([tuple(call.args[0].shape) for call in multinomial.call_args_list],[(2,),(4,),(3,),(7,),(2,)])
        self.assertTrue((actual[0]<torch.tensor(sizes)).all())
        self.assertTrue(torch.isfinite(logits[torch.arange(len(logits)),actual[0]]).all())
        # The sampling support is truncated just as in the inherited method;
        # returned scores still use its original untruncated Categorical.
        reference=UnifiedV3Policy.sample_indices(logits,selected=actual[0].tolist())
        for expected,result in zip(reference,actual):torch.testing.assert_close(expected,result,rtol=0,atol=0)
        with patch('torch.multinomial',wraps=torch.multinomial) as multinomial:
            actual=UnifiedParallelPolicy.sample_indices(logits,sizes=[2,2,3,2,2],generators=generators)
        self.assertEqual([tuple(call.args[0].shape) for call in multinomial.call_args_list],[(2,2),(3,),(2,2)])
        self.assertTrue((actual[0]<torch.tensor([2,2,3,2,2])).all())

    def test_grouped_sampler_padding_order_and_single_row_rng_contracts(self):
        a=torch.tensor([[0.,1.,2.,-torch.inf],[3.,0.,-torch.inf,-torch.inf]])
        b=torch.tensor([[0.,1.,2.,3.,4.,5.,6.]])
        def draw(order):
            generators={key:torch.Generator().manual_seed(seed) for key,seed in [('a',111),('b',222)]}
            parts={'a':a,'b':b};sizes={'a':[3,2],'b':[7]};width=max(parts[key].shape[1] for key in order)
            rows=torch.cat([torch.nn.functional.pad(parts[key],(0,width-parts[key].shape[1]),value=-torch.inf) for key in order])
            result=UnifiedParallelPolicy.sample_indices(rows,sizes=[size for key in order for size in sizes[key]],
                generators=[generators[key] for key in order for _ in sizes[key]])
            offset=0;chosen={}
            for key in order:
                chosen[key]=result[0][offset:offset+len(sizes[key])];offset+=len(sizes[key])
            return chosen,{key:generators[key].get_state() for key in order}
        full,full_states=draw(['a','b'])
        for order in (['b','a'],['a'],['b']):
            chosen,states=draw(order)
            for key in order:
                self.assertTrue(torch.equal(full[key],chosen[key]))
                self.assertTrue(torch.equal(full_states[key],states[key]))
        # With distinct generators every row keeps the original 1-D draw.
        logits=torch.tensor([[1.,2.,-torch.inf],[2.,0.,1.]])
        old_generators=[torch.Generator().manual_seed(31+i) for i in range(2)]
        new_generators=[torch.Generator().manual_seed(31+i) for i in range(2)]
        old=UnifiedV3Policy.sample_indices(logits,sizes=[2,3],generators=old_generators)
        new=UnifiedParallelPolicy.sample_indices(logits,sizes=[2,3],generators=new_generators)
        for expected,actual in zip(old,new):self.assertTrue(torch.equal(expected,actual))
        for expected,actual in zip(old_generators,new_generators):self.assertTrue(torch.equal(expected.get_state(),actual.get_state()))

    def test_grouped_sampler_selected_greedy_and_invalid_masks_match_original(self):
        logits=torch.tensor([[0.,-torch.inf,2.],[-torch.inf,1.,0.]])
        for dtype in (torch.float32,torch.bfloat16):
            for kwargs in (dict(selected=[2,1]),dict(selected=[1,0]),dict(greedy=True)):
                with self.subTest(dtype=dtype,kwargs=kwargs),patch('torch.multinomial',wraps=torch.multinomial) as multinomial:
                    old=UnifiedV3Policy.sample_indices(logits.to(dtype),**kwargs)
                    new=UnifiedParallelPolicy.sample_indices(logits.to(dtype),**kwargs)
                    self.assertEqual(multinomial.call_count,0)
                    for expected,actual in zip(old,new):self.assertTrue(torch.equal(expected,actual))
        for sampler in (UnifiedV3Policy.sample_indices,UnifiedParallelPolicy.sample_indices):
            with self.assertRaises(RuntimeError):sampler(logits,selected=[3,1])
            generator=torch.Generator().manual_seed(18)
            with self.assertRaises(RuntimeError):sampler(torch.full((2,3),-torch.inf),generators=[generator,generator])
        torch.manual_seed(84);old=UnifiedV3Policy.sample_indices(logits)
        torch.manual_seed(84);new=UnifiedParallelPolicy.sample_indices(logits)
        for expected,actual in zip(old,new):self.assertTrue(torch.equal(expected,actual))

    def test_all_business_heads_and_backbone_receive_finite_gradients(self):
        o=self.observation
        optimizer=torch.optim.SGD(self.model.parameters(),lr=.01)
        lp,_,ent=self.model.evaluate_batch([o],[action_for(o,0,2)])
        (-lp.mean()-.003*ent.mean()).backward()
        # Uniform scoring maps start at zero. They learn on the first step;
        # hidden layers receive the signal once those maps have been updated.
        for name in ('choice_head','quantity_head','position_head'):
            gradients=[p.grad for p in getattr(self.model,name).parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients),name)
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients),0,name)
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        lp,_,ent=self.model.evaluate_batch([o],[action_for(o,0,2)])
        (-lp.mean()-.003*ent.mean()).backward()
        for name in ('backbone','decoder','choice_head','quantity_head','position_head'):
            gradients=[p.grad for p in getattr(self.model,name).parameters() if p.grad is not None]
            self.assertTrue(gradients,name)
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients),name)
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients),0,name)

    def test_inference_input_cache_then_replay_and_adam_matches_uncached(self):
        model=self.model;observation=self.observation
        reference=UnifiedParallelPolicy(self.config)
        reference.load_state_dict(model.state_dict(),strict=True)
        optimizers=[torch.optim.Adam(m.parameters(),lr=1e-3) for m in (model,reference)]
        action=action_for(observation,0,2);probabilities=[]
        model.begin_training_inputs()
        try:
            for step in range(2):
                # Keep the cached model's inference entries across Adam. The
                # reference rebuilds features, and never starts an input cache.
                reference.backbone.shared_encoder._inference_signature=None
                with torch.inference_mode():
                    sampled=model.act(observation,greedy=True)
                    expected=reference.act(observation,greedy=True)
                self.assertEqual(sampled[0],expected[0])
                self.assertAlmostEqual(sampled[1],expected[1],places=4)
                for optimizer in optimizers:optimizer.zero_grad(set_to_none=True)
                actual=model.evaluate_batch([observation],[action])
                before=reference.evaluate_batch([observation],[action])
                for result,expected in zip(actual,before):
                    torch.testing.assert_close(result,expected,atol=1e-5,rtol=1e-5)
                probabilities.append(actual[0].detach().clone())
                for result in (actual,before):
                    (-result[0].mean()-.003*result[2].mean()).backward()
                reference_parameters=dict(reference.named_parameters())
                for name,parameter in model.named_parameters():
                    expected=reference_parameters[name]
                    if parameter.grad is None or expected.grad is None:
                        self.assertIsNone(parameter.grad,name)
                        self.assertIsNone(expected.grad,name)
                    else:
                        torch.testing.assert_close(parameter.grad,expected.grad,
                                                   atol=2e-6,rtol=1e-4,msg=name)
                for optimizer in optimizers:optimizer.step()
                for name,value in model.state_dict().items():
                    torch.testing.assert_close(value,reference.state_dict()[name],
                                               atol=2e-6,rtol=1e-4,msg=name)
            self.assertFalse(torch.equal(probabilities[0],probabilities[1]))
        finally:
            stats=model.end_training_inputs()
        self.assertGreater(stats['actor_cache_hits'],0)
        self.assertIsNone(model._input_tensors)

    def test_legacy_operation_balancing_is_retained_only_in_legacy_head(self):
        head=ParallelChoiceHead(128);contexts=torch.ones(21,128)
        first,second=OPERATIONS.index('deploy_troop'),OPERATIONS.index('wait')
        groups=torch.tensor([first]*20+[second]);counts=torch.bincount(groups,minlength=len(OPERATIONS)).float()
        result=head(contexts,groups,counts,torch.arange(21),1,21).exp()
        torch.testing.assert_close(result[:20].sum(),result[20],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(result.sum(),torch.tensor(1.),atol=1e-6,rtol=1e-6)

    def test_manifest_strict_roundtrip_and_old_new_rejection(self):
        self.assertEqual(self.model.replay_batch_limit,32)
        manifest=self.model.checkpoint_manifest();self.assertEqual(manifest['network_version'],'set-spatial-v3-parallel-flat')
        restored=policy_from_manifest(manifest);restored.load_state_dict(self.model.state_dict(),strict=True)
        self.assertEqual(restored.checkpoint_manifest(),manifest)
        old=UnifiedV3Policy(self.config);old_copy=policy_from_manifest(old.checkpoint_manifest())
        old_copy.load_state_dict(old.state_dict(),strict=True)
        with self.assertRaises(RuntimeError):old.load_state_dict(self.model.state_dict(),strict=True)
        with self.assertRaises(RuntimeError):restored.load_state_dict(old.state_dict(),strict=True)
        bad=deepcopy(manifest);bad['candidate_decoder']='unknown'
        with self.assertRaisesRegex(ValueError,'manifest'):policy_from_manifest(bad)
        with tempfile.TemporaryDirectory() as directory:
            path=directory+'/parallel.pt';new_learner=UnifiedGRPOLearner(self.model);new_learner.save(path)
            new_learner.load(path)
            with self.assertRaisesRegex(ValueError,'manifest'):UnifiedGRPOLearner(old).load(path)


if __name__=='__main__':unittest.main()
