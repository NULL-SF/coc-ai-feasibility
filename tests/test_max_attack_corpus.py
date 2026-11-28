import unittest
import numpy as np
from tools.build_max_attack_corpus import JournalActor
class CorpusProgramTests(unittest.TestCase):
 def test_native_siege_troop_alias_matches_legal_siege_resource(self):
  e=dict(journal=[dict(step=0,commands=[dict(kind='troop',data=4000135)],action=dict(resource=4,count_index=0,cell=17))])
  wait=dict(kind='wait',type_id=0,count_mask=[True,False,False,False],spatial=False)
  siege=dict(kind='siege',type_id=4000135,source='army',count_mask=[True,False,False,False],spatial=True,position_mask=np.ones((48,48),bool))
  a=JournalActor(e);action,_,_,_=a.act(dict(global_=None,**{'global':[0,0,0],'resources':[wait,siege]}))
  self.assertEqual(action,dict(resource=1,count_index=0,cell=17));self.assertEqual(dict(a.misses),{})
 def test_unavailable_reference_action_keeps_wait_legal(self):
  e=dict(journal=[dict(step=0,commands=[dict(kind='hero',data=28000000)],action=dict(resource=1,count_index=0,cell=17))])
  a=JournalActor(e);action,_,_,_=a.act({'global':[0,0,0],'resources':[dict(kind='wait',type_id=0,count_mask=[True,False,False,False],spatial=False)]})
  self.assertEqual(action,dict(resource=0,count_index=0));self.assertEqual(a.misses['resource_unavailable'],1)
if __name__=='__main__':unittest.main()
