import json,tempfile,unittest
from pathlib import Path
import torch
from training.layout_exploration import train

class ProtocolTest(unittest.TestCase):
 def test_resume_rejects_wrong_entity_protocol_before_loading_weights(self):
  config=json.loads(Path('configs/entity-set-autonomous-v1.json').read_text())
  catalog=dict(eligible=[],summary={})
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp);torch.save(dict(entity_set_protocol={'policy':'wrong'},attack_policy=config['attack_policy']),path/'latest.pt')
   with self.assertRaisesRegex(ValueError,'protocol mismatch'):
    train(config,path,catalog,device='cpu',resume=True)

if __name__=='__main__':unittest.main()
