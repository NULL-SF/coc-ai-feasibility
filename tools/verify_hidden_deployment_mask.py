import copy,json
import numpy as np
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from original_data_catalog import record,level_value

x=json.load(open('visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json'))
s=copy.deepcopy(x['scenario']); p=x['profile']
s.update(policy_input_encoding='typed-entities-v1',policy_entity_set_current=True,policy_entity_set_draft=True,policy_native_positions=True,policy_position_subdivisions=2)
t=copy.deepcopy(s)
before=len(t['layout'].get('traps',[]))
t['layout']['traps']=[]
hidden=[o for o in t['layout']['buildings'] if level_value(record('buildings',o['data']),max(0,o.get('lvl',0)),'Hidden','FALSE')=='TRUE']
t['layout']['buildings']=[o for o in t['layout']['buildings'] if o not in hidden]
with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True) as env:
 states=[]
 for scenario in (s,t):
  env.reset(scenario,attack_options=p,army_plan=x['plan']);states.append(env.policy_state())
 print(json.dumps(dict(traps=before,hidden_buildings=len(hidden),different_half_cells=int(np.count_nonzero(np.array(states[0]['deployment_mask_half'])!=np.array(states[1]['deployment_mask_half']))),different_cells=int(np.count_nonzero(np.array(states[0]['deployment_mask'])!=np.array(states[1]['deployment_mask']))))),flush=True)
