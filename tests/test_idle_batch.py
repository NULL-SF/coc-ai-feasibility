"""Batched forced-wait protocol: boundaries, readiness and complete endpoints."""
import json,struct,unittest
from types import SimpleNamespace
from coc_battle import HeadlessBattle
from packed_battle_observations import PackedObservations

class IdleProtocolTests(unittest.TestCase):
    def environment(self,intervals,*,ready=False,ended=False):
        payload=json.dumps(dict(intervals=intervals,decision_ready=ready)).encode()
        frames=[]
        for i,interval in enumerate(intervals):
            step=interval['before']+interval['ticks']
            frames.append(struct.pack('<8I',0x31434f43,step,step,0,0,int(ended and i==len(intervals)-1),0,0))
        raw=struct.pack('<I',len(payload))+payload+b''.join(frames)
        # This fixture supplies the CPU binary-RPC protocol, not a CUDA world.
        env=HeadlessBattle.__new__(HeadlessBattle,backend='android');env.policy_observer=True;env.frame=dict(step=0,ended=False)
        env.env=SimpleNamespace(mode=1,level=2,attacker=3,inventory=[],step_index=0)
        env.command_log=[];env.decoder=PackedObservations(None)
        env.stepper=SimpleNamespace(exports_sync=SimpleNamespace(advance_idle=lambda *a:raw))
        return env,raw
    def interval(self,before,ticks):return dict(before=before,ticks=ticks,revealed=[],commands=[])
    def test_every_boundary_retained_until_readiness(self):
        env,_=self.environment([self.interval(0,8),self.interval(8,8)],ready=True)
        initial=env.frame;result=env.advance_idle(240)
        self.assertEqual(env.env.step_index,16);self.assertEqual(env.frame['step'],16)
        self.assertIs(result['intervals'][0]['before_frame'],initial)
        self.assertEqual(result['intervals'][1]['before_frame']['step'],8)
        self.assertTrue(result['decision_ready'])
    def test_already_ready_leaves_frame_unchanged(self):
        env,_=self.environment([],ready=True);initial=env.frame
        result=env.advance_idle();self.assertIs(initial,env.frame);self.assertEqual(env.env.step_index,0)
    def test_exact_budget_and_terminal_shortening(self):
        env,_=self.environment([self.interval(0,240)]);env.advance_idle();self.assertEqual(env.frame['step'],240)
        env,_=self.environment([self.interval(0,5)],ended=True);env.advance_idle();self.assertTrue(env.frame['ended'])
    def test_unexplained_early_stop_or_missing_endpoint_rejected(self):
        env,_=self.environment([self.interval(0,8)])
        with self.assertRaises(RuntimeError):env.advance_idle()
        env,raw=self.environment([self.interval(0,8)],ready=True)
        env.stepper.exports_sync.advance_idle=lambda *a:raw[:-1]
        with self.assertRaises(RuntimeError):env.advance_idle()

class IdleReadinessRolloutTests(unittest.TestCase):
    def test_newly_ready_action_uses_latest_frame(self):
        from unittest.mock import patch
        from training.layout_rollout import episode
        class Env:
            initial_scenario={}
            env=SimpleNamespace(level=1,mode=2)
            stepper=SimpleNamespace(exports_sync=SimpleNamespace(battle_outcome=lambda *a:dict(ended=True,stars=0,destruction=0,remaining_native=0)))
            def battle_outcome(self):return self.stepper.exports_sync.battle_outcome()
            def reset(self,*a,**kw):self.frame=dict(step=0,ended=False)
            def policy_state(self):return dict(observation_step=self.frame['step'],entities=[])
            def advance(self,ticks,*a,**kw):
                self.frame=dict(step=self.frame['step']+ticks,ended=self.frame['step']>=256)
                return dict(commands=[])
            def advance_idle(self,budget):
                before=self.frame;self.frame=dict(step=before['step']+8,ended=False)
                return dict(decision_ready=True,intervals=[dict(before=before['step'],before_frame=before,ticks=8,revealed=[],commands=[])])
        class Observer:
            def __init__(self,*a,**kwargs):pass
            def build(self,frame,native,**kw):
                assert frame['step']==native['observation_step'],'Stale frame at readiness'
                resources=[dict(kind='wait')]
                if frame['step']!=8:resources.append(dict(kind='troop'))
                return dict(resources=resources)
            def record(self,*a):pass
            def record_motion_frame(self,*a):pass
        model=SimpleNamespace(act=lambda *a:({'resource':0,'count_index':0},0.,0.,None))
        with patch('training.layout_rollout.SpatialObserver',Observer),patch('training.layout_rollout.native_actions',lambda *a:[]):
            result,steps=episode(Env(),{},dict(army=[]),dict(army=[]),model,version=0,layout_id='test',label='test',batch_idle=True)
        self.assertEqual(result['ticks'],264)
        self.assertEqual([s['ticks'] for s in steps],[256,8])

if __name__=='__main__':unittest.main()
