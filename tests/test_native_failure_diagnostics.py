import unittest,tempfile,json
from types import SimpleNamespace
from training.native_failure_diagnostics import watch_native,record_failure

class Signal:
 def __init__(self):self.handlers={};self.calls=0
 def on(self,name,fn):self.handlers[name]=fn;self.calls+=1
class NativeFailureDiagnosticsTests(unittest.TestCase):
 def test_submit_forwards_diagnostic_directory_without_changing_default(self):
  from training.process_rollout import ProcessRollouts
  sent=[];pool=SimpleNamespace(closed=False,fatal_error=None,serial=0,pending={},device_for_episode={},inference_models=[None],tasks=SimpleNamespace(put=sent.append))
  ProcessRollouts.submit(pool,{}, {},None,version=8,layout_id='case',failure_directory='/tmp/owned-diagnostics')
  self.assertEqual(sent[-1][-1]['failure_directory'],'/tmp/owned-diagnostics')
  ProcessRollouts.submit(pool,{}, {},None,version=8,layout_id='case')
  self.assertNotIn('failure_directory',sent[-1][-1])
 def test_events_are_recorded_once_without_native_calls(self):
  session=Signal();script=Signal();env=SimpleNamespace(runtime=SimpleNamespace(session=session),stepper=script,pid=123)
  actor=SimpleNamespace(native_events=[]);stop=SimpleNamespace(is_set=lambda:False)
  watch_native(env,actor,stop);watch_native(env,actor,stop);self.assertEqual(session.calls,1);self.assertEqual(script.calls,1)
  session.handlers['detached']('process-terminated',SimpleNamespace(summary='SIGSEGV',report='native stack'))
  script.handlers['destroyed']();self.assertEqual(len(actor.native_events),2);self.assertEqual(actor.native_events[0]['crash_report'],'native stack');self.assertFalse(actor.native_events[0]['expected_shutdown']);self.assertEqual(env.pid,123)
 def test_failure_keeps_native_exit_code_task_and_actions(self):
  process=SimpleNamespace(pid=111,poll=lambda:-11);server=SimpleNamespace(poll=lambda:None)
  env=SimpleNamespace(host_service=SimpleNamespace(components=[(process,222,None)],server=server),pid=222,episode_id='episode',reset_info={'resident_episode':8},army_plan={'army':[]},initial_scenario={'seed':17},command_log=[])
  actions=[{'phase':'battle','clock':10,'action':{'quantity':8}}];actor=SimpleNamespace(action_history=actions,native_events=[])
  with tempfile.TemporaryDirectory() as directory:
   path=record_failure(directory,worker_index=2,task_id=9,scenario={'seed':17},profile={},task={'version':8,'inference_rng_state':'not serialized'},actor=actor,env=env,traceback='script destroyed')
   value=json.loads(path.read_text());self.assertEqual(value['native_components'][0]['returncode'],-11);self.assertEqual(value['action_history'],actions);self.assertEqual(value['task']['version'],8);self.assertNotIn('inference_rng_state',value['task']);self.assertEqual(env.pid,222)
