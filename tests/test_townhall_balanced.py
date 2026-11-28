import unittest
from collections import Counter
from training.layout_tasks import townhall_balanced_training_case

class SamplingTest(unittest.TestCase):
 def test_balances_halls_cycles_families_and_excludes_detection(self):
  def item(th,family,split='train'):
   return {'entry':{'townhall':th,'id':f'{th}-{family}-{split}'},'family':str(family),'split':split}
  cat={'eligible':[item(1,'a'),item(11,'b'),item(11,'c'),item(11,'d'),item(1,'heldout','validation')]}
  sampled=[townhall_balanced_training_case(cat,i) for i in range(12)]
  self.assertEqual(Counter(r['entry']['townhall'] for r in sampled),{1:6,11:6})
  self.assertEqual({r['family'] for r in sampled if r['entry']['townhall']==11},{'b','c','d'})
  self.assertTrue(all(r['split']=='train' for r in sampled))
  self.assertEqual(sampled,[townhall_balanced_training_case(cat,i) for i in range(12)])

 def test_seeded_hall_order_is_balanced_reproducible_and_reshuffled(self):
  cat={'eligible':[{'entry':{'townhall':th,'id':str(th)},'family':str(th),'split':'train'} for th in range(1,19)]}
  def order(seed):return [townhall_balanced_training_case(cat,i,shuffle_seed=seed)['entry']['townhall'] for i in range(54)]
  a=order(17)
  self.assertEqual(a,order(17));self.assertNotEqual(a,order(18))
  for start in (0,18,36):self.assertEqual(set(a[start:start+18]),set(range(1,19)))
  self.assertNotEqual(a[:18],a[18:36])

if __name__=='__main__':unittest.main()

class DiversityTest(unittest.TestCase):
 def test_equivalent_order_and_loadout_identity(self):
  from training.layout_exploration import summarize_army_diversity
  first={'army':[{'type_id':1,'count':2},{'type_id':2,'count':1}],'equipment':[{'hero_type_id':3,'item_type_ids':[7,8]}]}
  reversed_order={'army':list(reversed(first['army'])),'equipment':first['equipment']}
  different={'army':first['army'],'equipment':[{'hero_type_id':3,'item_type_ids':[8,7]}]}
  result=summarize_army_diversity([first,reversed_order,different])
  self.assertEqual(result['unique_plans'],2)
  self.assertAlmostEqual(result['dominant_fraction'],2/3)
