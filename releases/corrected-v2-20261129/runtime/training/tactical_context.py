"""Derived public battle context with task-appropriate numerical scales.

No layout IDs, future outcomes, hidden defenses or unscouted stock are used.
All unit multiplicities remain represented; this is additional context for
resource selection, not a replacement for grid/entity encoding.
"""
import math
import numpy as np
from .observation_transport import entity_arrays
from coc_battle.spatial import KINDS
GLOBAL_NAMES=('elapsed_30s','elapsed_log','destruction','own_count_32','own_hero_count_4',
 'own_hp_mean','own_hp_min','own_hp_known_fraction','own_center_x','own_center_y','own_spread',
 'enemy_unit_count_32','enemy_building_count_128','nearest_enemy_distance',
 'army_remaining_fraction','spell_remaining_fraction','hero_remaining_fraction','siege_remaining_fraction',
 'own_damage_mean','own_troop_count_32','command_age_8s','command_age_known')
LOCAL_NAMES=tuple('kind_'+k for k in KINDS)+('level','remaining_fraction','donated','deployed',
 'same_type_count_32','same_type_hp_mean','same_type_hp_min','same_type_hp_known_fraction',
 'same_type_center_x','same_type_center_y')
FEATURE_NAMES=GLOBAL_NAMES+LOCAL_NAMES
SIZE=len(FEATURE_NAMES)

def resource_context(observation):
 extent=observation['grid'].shape[-1]
 a=observation.get('entity_arrays')
 if a is None:a=entity_arrays(observation['entities'])
 f=a['features'];pos=a['positions'];ids=a['ids'];known=f[:,9]>.5
 alive=(~known)|(f[:,6]>0);own=(f[:,10]>.5)&(f[:,21]>.5)&alive
 enemies=(f[:,11]>.5)&alive;buildings=enemies&(f[:,20]>.5)&(ids!=1000010)
 enemy_units=enemies&(f[:,21]>.5);heroes=own&(ids//1000000==28);hp=own&known
 center=pos[own].mean(0) if own.any() else np.zeros(2)
 spread=float(np.linalg.norm(pos[own]-center,axis=1).mean()/extent) if own.any() else 0.
 nearest=float(np.linalg.norm(pos[own,None]-pos[None,buildings],axis=-1).min()/extent) if own.any() and buildings.any() else 0.
 def remaining(kind):
  rr=[i for i in observation['items'] if i['kind']==kind and i.get('source') in ('army','donated')]
  selected=sum((i.get('selected') or 0) for i in rr);return sum((i.get('remaining') or 0) for i in rr)/max(1,selected)
 t=float(observation['global'][2])*180;age=observation.get('control_age_seconds')
 global_features=[t/30,math.log1p(t)/math.log(181),float(observation['global'][3]),int(own.sum())/32,int(heroes.sum())/4,
  float(f[hp,8].mean()) if hp.any() else 0.,float(f[hp,8].min()) if hp.any() else 0.,int(hp.sum())/max(1,int(own.sum())),
  float(center[0]/extent),float(center[1]/extent),spread,int(enemy_units.sum())/32,int(buildings.sum())/128,nearest,
  remaining('troop'),remaining('spell'),remaining('hero'),remaining('siege'),
  float((1-f[hp,8]).mean()) if hp.any() else 0.,int((own&(ids//1000000==4)).sum())/32,
  float(age)/8 if age is not None else 0.,float(age is not None)]
 rows=[];cache={}
 for r in observation['resources']:
  ident=r['type_id']
  if ident not in cache:
   same=own&(ids==ident);sk=same&known;sc=pos[same].mean(0) if same.any() else np.zeros(2)
   cache[ident]=[int(same.sum())/32,float(f[sk,8].mean()) if sk.any() else 0.,float(f[sk,8].min()) if sk.any() else 0.,int(sk.sum())/max(1,int(same.sum())),float(sc[0]/extent),float(sc[1]/extent)]
  local=[float(r['kind']==k) for k in KINDS]+[float(r.get('level') or 0)/100,
    float(r['features'][1])/max(float(r['features'][2]),1e-6) if r['kind'] in ('troop','spell','hero','siege','ability') else 0.,float(r.get('source')=='donated'),float(r['features'][3])]+cache[ident]
  rows.append(global_features+local)
 return np.asarray(rows,dtype=np.float32).reshape(len(rows),SIZE)


def resource_category(resource):
    """Nine power-of-two WAIT categories plus the seven active action kinds."""
    if resource['kind']=='wait':
        ticks=resource.get('wait_ticks',8);index=round(math.log2(ticks/8))
        if not 0<=index<=8 or ticks!=8*2**index:raise ValueError('Categorical tactical head requires power-of-two WAIT durations')
        return index
    return 8+KINDS.index(resource['kind'])
