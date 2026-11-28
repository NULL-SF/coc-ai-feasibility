"""Public combat-state readout, complementary to complete spatial encoding.

Keeps the original map/entity/catalog inputs. The extra branch makes dynamic
army quantities explicit instead of requiring them to emerge from summing all
unlocked, mostly unselected account options. It never changes native actions.
"""
import math
import numpy as np
import torch
from torch import nn
from coc_battle.spatial import KINDS
from training.observation_transport import entity_arrays

FEATURE_NAMES=(
 'elapsed_fraction','log_elapsed','destruction_fraction',
 'undeployed_army_housing_fraction','undeployed_unit_fraction','selected_troop_types','undeployed_troop_type_fraction',
 'undeployed_hero_fraction','active_hero_fraction','ready_ability_fraction','lost_hero_fraction',
 'remaining_spell_housing_fraction','remaining_spell_count_fraction','remaining_spell_type_fraction',
 'siege_deployment_ready','siege_unload_ready','reinforcement_ready',
 'log_friendly_live_count','log_enemy_live_count','friendly_hp_fraction','hero_hp_fraction',
 'friendly_centroid_x','friendly_centroid_y','friendly_spread','friendly_present',
 'visible_building_alive_fraction','visible_building_hp_fraction','nearest_building_distance',
 *('resource_fraction_'+kind for kind in KINDS),
 'undeployed_heroes_absolute','remaining_spell_housing_absolute','remaining_army_housing_absolute','log_friendly_hp')
FEATURE_SIZE=len(FEATURE_NAMES)
assert FEATURE_SIZE==40


def combat_state_features(obs):
 if obs['phase']!='battle':return np.zeros(FEATURE_SIZE,np.float32)
 extent=obs['grid'].shape[-1]
 items=obs['items'];troops=[i for i in items if i['kind']=='troop' and i.get('source')=='army' and i.get('selected',0)>0];heroes=[i for i in items if i['kind']=='hero' and i.get('source')=='army' and i.get('selected',0)>0];spells=[i for i in items if i['kind']=='spell' and i.get('source')=='army' and i.get('selected',0)>0]
 def remaining(rows):return sum(i.get('remaining',0) or 0 for i in rows)
 def selected(rows):return sum(i.get('selected',0) or 0 for i in rows)
 def housing(rows):return sum((i.get('remaining',0) or 0)*i['features'][5]*50 for i in rows)
 army_cap=max(1,float(obs['global'][5])*400);spell_cap=max(1,float(obs['global'][6])*20);hero_cap=max(1,float(obs['global'][7])*4)
 resources=obs['resources'];kind_counts={k:sum(r['kind']==k for r in resources) for k in KINDS}
 a=obs.get('entity_arrays')
 if a is None:a=entity_arrays(obs['entities'])
 f=np.asarray(a['features']);ids=np.asarray(a['ids']);positions=np.asarray(a['positions'])
 if len(f):
  known=f[:,9]>.5;live=(~known)|(f[:,6]>0);unit=f[:,21]>.5;friendly=unit&(f[:,10]>.5)&live;enemy=unit&(f[:,11]>.5)&live;hero=friendly&(ids//1000000==28);building=(f[:,20]>.5)&(ids!=1000010);live_building=building&live
  def health(mask):
   mask=mask&known;maximum=float(f[mask,7].sum());return float(f[mask,6].sum()/maximum) if maximum>0 else 0.
  centroid=positions[friendly].mean(0) if friendly.any() else np.zeros(2);spread=float(np.sqrt(((positions[friendly]-centroid)**2).sum(1).mean())) if friendly.any() else 0.
  distance=float(np.sqrt(((positions[live_building]-centroid)**2).sum(1)).min()) if friendly.any() and live_building.any() else 0.
  live_heroes=int(hero.sum());friendly_health=health(friendly);hero_health=health(hero);building_health=health(building);alive_fraction=float(live_building.sum()/max(1,building.sum()));friendly_hp=float(f[friendly&known,6].sum()*100)
 else:
  centroid=np.zeros(2);spread=distance=live_heroes=friendly_health=hero_health=building_health=alive_fraction=friendly_hp=0
 # Grid live counts retain unknown-HP semantics exactly as the public observer.
 friendly_count=float(np.asarray(obs['grid'])[7].sum());enemy_count=float(np.asarray(obs['grid'])[8].sum());hero_left=remaining(heroes);troop_housing=housing(troops);spell_housing=housing(spells);seconds=max(0.,float(obs['global'][2])*180)
 values=[float(obs['global'][2]),math.log1p(seconds)/math.log(181),float(obs['global'][3]),troop_housing/army_cap,remaining(troops)/max(1,selected(troops)),len(troops)/40,sum(i.get('remaining',0)>0 for i in troops)/max(1,len(troops)),hero_left/hero_cap,live_heroes/hero_cap,kind_counts['ability']/hero_cap,max(0,selected(heroes)-hero_left-live_heroes)/hero_cap,spell_housing/spell_cap,remaining(spells)/max(1,selected(spells)),sum(i.get('remaining',0)>0 for i in spells)/max(1,len(spells)),float(kind_counts['siege']>0),float(kind_counts['unload']>0),float(kind_counts['reinforcement']>0),math.log1p(friendly_count)/math.log(401),math.log1p(enemy_count)/math.log(401),friendly_health,hero_health,float(centroid[0])/extent,float(centroid[1])/extent,spread/extent,float(friendly_count>0),alive_fraction,building_health,distance/math.hypot(extent,extent),*[kind_counts[k]/max(1,len(resources)) for k in KINDS],hero_left/4,spell_housing/20,troop_housing/400,math.log1p(max(0,friendly_hp))/math.log(100001)]
 result=np.asarray(values,np.float32)
 if result.shape!=(FEATURE_SIZE,) or not np.isfinite(result).all():raise ValueError('Invalid semantic combat state')
 return result


class SemanticBackbone(nn.Module):
 """Zero-start residual state readout around the same shared physical encoder."""
 def __init__(self,base):
  super().__init__();self.base=base;self.semantic=nn.Sequential(nn.Linear(FEATURE_SIZE,64),nn.SiLU(),nn.Linear(64,256))
  nn.init.zeros_(self.semantic[-1].weight);nn.init.zeros_(self.semantic[-1].bias)
 @property
 def device(self):return self.base.device
 @property
 def map_channels(self):return self.base.map_channels
 @property
 def types(self):return self.base.types
 @property
 def item_encoder(self):return self.base.item_encoder
 @property
 def typed_encoder(self):return self.base.typed_encoder
 def type_embeddings(self,rows):return self.base.type_embeddings(rows)
 def encode_action_resources(self,observations):return self.base.encode_action_resources(observations)
 def forward(self,obs):return self.forward_batch([obs])
 def forward_batch(self,observations,static_draft=None):
  fused,maps=self.base.forward_batch(observations,static_draft=static_draft)
  return self._add_semantic(fused,observations),maps
 def forward_combat_batch(self,observations):
  fused,maps,resources=self.base.forward_combat_batch(observations)
  return self._add_semantic(fused,observations),maps,resources
 def _add_semantic(self,fused,observations):
  context=torch.as_tensor(np.stack([combat_state_features(o) for o in observations]),device=self.device)
  mask=torch.as_tensor([o['phase']=='battle' for o in observations],device=self.device,dtype=fused.dtype)
  return fused+self.semantic(context)*mask[:,None]
 def encode_static_draft(self,observations):return self.base.encode_static_draft(observations)

def attach_semantic_backbone(model):
 model.backbone=SemanticBackbone(model.backbone).to(model.device)
 for head in (model.draft,model.combat):object.__setattr__(head,'backbone',model.backbone)
 return model
