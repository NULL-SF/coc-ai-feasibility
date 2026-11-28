"""Player-observable 50x50 state, lossless entity rows and native action candidates.

No entity limit/truncation, raw IDs are association keys only. Overlapping units
are separate rows and additive grid counts. Unknown values have known masks.
"""
from collections import defaultdict
from functools import lru_cache
import math
import numpy as np
from ._legacy import NATIVE
from original_data_catalog import catalog, record, level_value
from .draft_context import build_draft_context
from .attack_configuration import configuration, item_features, attribute, capacity_attributes, nominal_attributes, selected_capacity_usage

from reinforcement_selection import deployment_selection, deployment_lock
from native_coordinates import MAP_TILES
SIZE = MAP_TILES
SCHEMA = 'coc-spatial-input-v2-native-extent'
NATIVE_SCHEMA = 'coc-spatial-input-v3-native-integer-positions'
KINDS = ('wait', 'troop', 'spell', 'hero', 'ability', 'siege', 'reinforcement', 'unload')
COUNTS = (1, 2, 4, 8)
CHANNELS = ('x', 'y', 'deployment_allowed', 'placement_known', 'building_occupancy',
            'wall_occupancy', 'obstacle_occupancy', 'attacker_count', 'defender_count',
            'unknown_team_count', 'attacker_hp', 'defender_hp', 'unknown_team_hp',
            'hp_known_count', 'level_sum', 'level_known_count', 'visible_trap_count',
            'effect_count', 'building_hp', 'building_hp_known', 'entity_count')
ENTITY_SIZE = 36
ITEM_SIZE = 12
GLOBAL_SIZE = 24

@lru_cache(None)
def vocabulary():
    tables = ('buildings', 'characters', 'heroes', 'spells', 'traps', 'obstacles', 'hero_flags', 'character_items', 'projectiles', 'guardians')
    return {ident: i+1 for i, ident in enumerate(sorted({ident for t in tables for ident in catalog(t)}))}

def type_index(ident):
    return vocabulary().get(ident, 0)

@lru_cache(None)
def _meta(ident):
    table = {1:'buildings',4:'characters',28:'heroes',26:'spells',12:'traps',8:'obstacles',73:'pets'}.get(ident//1000000)
    if table is None:
        return None
    try: return record(table, ident)
    except ValueError: return None

@lru_cache(32768)
def _entity_metadata_features(ident,level):
    meta=_meta(ident);features=[]
    for field in ('AttackRange','Radius','Speed'):
        raw=level_value(meta,max(0,(level or 1)-1),field,'') if meta else ''
        features.extend((float(raw)/10000 if raw else 0,float(bool(raw))))
    return tuple(features)

@lru_cache(32768)
def _footprint_values(ident, level):
    meta = _meta(ident)
    return tuple(int(level_value(meta,max(0,(level or 1)-1),k,'1')) for k in ('Width','Height')) if meta else (1,1)

def _footprint(ident,level):
    return list(_footprint_values(ident,level))

def _rect(grid, channel, x, y, w, h, value=1):
    # Native buildings use lower-left footprint coordinates. Cells [x,x+1).
    x0,y0=max(0,math.floor(x)),max(0,math.floor(y))
    x1,y1=min(SIZE,math.ceil(x+w)),min(SIZE,math.ceil(y+h))
    grid[channel,y0:y1,x0:x1] += value

class SpatialObserver:
    def __init__(self, scenario, profile=None, *, scouting=None, wait_ticks=None, legacy_configuration=True):
        self.wait_ticks=tuple(wait_ticks or (8,))
        if self.wait_ticks[0]!=8 or any(isinstance(t,bool) or not isinstance(t,int) or t<8 or t>2048 for t in self.wait_ticks) or tuple(sorted(set(self.wait_ticks)))!=self.wait_ticks:raise ValueError("Invalid WAIT durations")
        self.position_subdivisions=scenario.get("policy_position_subdivisions",1)
        if type(self.position_subdivisions) is not int or self.position_subdivisions not in (1,2):raise ValueError("Invalid position subdivisions")
        self.native_positions=bool(scenario.get("policy_native_positions",False))
        if self.native_positions and self.position_subdivisions!=2:raise ValueError("Native offsets require half-tile parent regions")
        self.position_size=SIZE*self.position_subdivisions
        self.scenario=scenario
        self.context=build_draft_context(scenario,profile,scouting=scouting)
        self.attack_configuration=configuration(scenario,self.context['attack_options']) if legacy_configuration else None
        self.previous_positions={}
        self.motion_cache={}
        self.last_action=None
        self.command_history=[]
        self.seen_public={}
        self.seen_traps={}
        self.configuration_attributes=[]
        if legacy_configuration:
            self.configuration_attributes=capacity_attributes(self.context['attack_options'])
            for group,table in (('visible_buildings','buildings'),('visible_obstacles','obstacles')):
                for obj in self.context['target'].get(group,[]):
                    x,y=obj['position_tiles']
                    if obj.get('aim_angle') is not None:
                        angle=math.radians(obj['aim_angle'])
                        for component,value in enumerate((math.sin(angle),math.cos(angle))):
                            self.configuration_attributes.append(attribute('public_direction',
                                [x/SIZE,y/SIZE,value,component],subject=obj['type_id']))
                    if 'weapon_level' in obj:
                        self.configuration_attributes.append(attribute('public_weapon',[x/SIZE,y/SIZE,obj['weapon_level']/20],subject=obj['type_id']))

    def record(self, commands, action=None):
        self.command_history.extend(commands)
        if action is not None:
            self.last_action=dict(action)
            choices=getattr(self,'last_control_resources',())
            index=action.get('resource')
            if isinstance(index,int) and 0<=index<len(choices):
                chosen=choices[index]
                self.last_action.update(previous_type_id=chosen['type_id'],previous_level=chosen.get('level'),
                                        previous_source=chosen.get('source','unknown'))
            self.last_decision_commands=list(commands)

    def record_motion_frame(self,frame,revealed=()):
        """Maintain the same last-interval velocities during forced waiting.

        Static public coordinates stay fixed. Hidden buildings/traps never
        enter this cache before reveal. No grid/entity feature rows are built.
        """
        step=frame['step'];revealed=set(revealed)
        if not hasattr(self,'_public_motion_keys'):
            offset=0 if self.scenario['layout'].get('exp_ver')==2 else 3
            visible={(o['type_id'],*o['position_tiles']) for g in ('visible_buildings','visible_obstacles') for o in self.context['target'].get(g,[])}
            self._public_motion_keys={(o['id'],o['data']) for g in ('buildings','obstacles') for o in self.scenario['layout'].get(g,[])
                if (o['data'],o['x']+offset,o['y']+offset) in visible}
        for o in frame['entities']:
            key=(o['id'],o['data']);family=o['data']//1000000
            if key in self._public_motion_keys:continue
            if family in (1,12) and f"{o['id']}:{o['data']}" not in revealed:continue
            if o['kind'] in (0,10) and family!=1:continue
            x,y=o['x_raw']/512,o['y_raw']/512
            previous=self.previous_positions.get(key);velocity=[0.,0.];known=False
            if previous is not None and step>previous[2]:
                dt=(step-previous[2])*.016;velocity=[(x-previous[0])/dt,(y-previous[1])/dt];known=True
            if previous is None or step>previous[2]:
                self.previous_positions[key]=(x,y,step);self.motion_cache[key]=(step,velocity,known)

    def build(self, frame=None, native=None, *, previous_ticks=0, phase='battle', compact_draft=False):
        if phase not in ('draft','battle'):raise ValueError('Invalid spatial phase')
        if compact_draft and (phase!='draft' or frame is not None or native is not None):raise ValueError('Compact draft needs an initial draft snapshot')
        if not compact_draft and self.attack_configuration is None:raise ValueError('Legacy observation requires legacy configuration')
        if phase=='battle' and (frame is None or native is None):raise ValueError('Battle needs current native observation')
        if native is not None and native.get('observation_step',frame['step'])!=frame['step']:
            raise ValueError('Stale native policy state')
        grid=None
        if not compact_draft:
            grid=np.zeros((len(CHANNELS),SIZE,SIZE),np.float32)
            grid[0]=np.arange(SIZE,dtype=np.float32)[None,:]/SIZE
            grid[1]=np.arange(SIZE,dtype=np.float32)[:,None]/SIZE
        if native is not None:
            if native.get('map_size',[SIZE,SIZE]) != [SIZE,SIZE]:raise ValueError('Unsupported native map extent; never crop deployment space')
            mask=np.asarray(native['deployment_mask_half' if self.position_subdivisions==2 else 'deployment_mask'],dtype=bool).reshape(self.position_size,self.position_size)
            grid[2]=mask.reshape(SIZE,self.position_subdivisions,SIZE,self.position_subdivisions).any(axis=(1,3));grid[3]=1
        else: mask=np.zeros((self.position_size,self.position_size),bool)
        if native is not None and self.attack_configuration is not None and 'hero_modes' in native:
            self.attack_configuration['modes'].update({x['id']: x['cnt'] for x in native['hero_modes']})
        # Associate public static objects without publishing file IDs or secret rows.
        offset=0 if self.scenario['layout'].get('exp_ver')==2 else 3
        initial={(o['data'],o['x']+offset,o['y']+offset):o for group in ('buildings','obstacles','heroFlags') for o in self.scenario['layout'].get(group,[])}
        public={}
        for group in ('visible_buildings','visible_obstacles'):
            for o in self.context['target'].get(group,[]):
                x,y=o['position_tiles'];src=initial.get((o['type_id'],x,y))
                if src is not None:public[(src['id'],o['type_id'])]=o
        recalled={(u['id'],u['data']) for g in (native or {}).get('recalled_groups',[]) for u in g['units']}
        # Native managers retain recalled objects. They are hand resources,
        # not battlefield occupancy, HP totals, motion or ability candidates.
        actual=[u for u in (native or {}).get('entities',[]) if (u['id'],u['data']) not in recalled]
        for key in recalled:
            self.previous_positions.pop(key,None);self.motion_cache.pop(key,None)
        runtime={(o['id'],o['data']):o for o in actual}
        rows=[]
        for key,o in public.items():
            dynamic=runtime.get(key)
            # Native buildings may be removed after destruction. Keep known-dead memory,
            # never infer zero HP merely from an absent observation.
            if dynamic is None and key in self.seen_public:
                dynamic=dict(self.seen_public[key])
                # A previously observed public static object removed from the complete
                # native object manager is no longer present on the battlefield.
                if dynamic.get('max_hp_raw',0)>0:dynamic['hp_raw']=0
                dynamic['runtime_present']=False
            if dynamic is not None:self.seen_public[key]=dict(dynamic)
            x,y=o['position_tiles']
            if dynamic is not None and 'x_raw' in dynamic and 'y_raw' in dynamic:
                x,y=dynamic['x_raw']/512,dynamic['y_raw']/512
            level=(dynamic or {}).get('level',o.get('level'))
            rows.append(self._row(dict(o,**(dynamic or {})),o['type_id'],x,y,level,1,
                'building' if group_of(o['type_id'])=='building' else 'obstacle',o.get('footprint_tiles',[1,1]),key,frame))
        for o in actual:
            key=(o['id'],o['data']);family=o['data']//1000000
            if key in public:continue
            hidden_building=family==1 and level_value(_meta(o['data']),max(0,o.get('level',1)-1),'Hidden','FALSE')=='TRUE' if family==1 and _meta(o['data']) else False
            if (family==12 or hidden_building) and not o.get('revealed'):continue
            if family==12:
                o=dict(o,trap_spent=o.get('trap_spent',o.get('runtime_present') is False))
                self.seen_traps[key]=dict(o)
            if self.scenario.get('policy_input_encoding')=='typed-entities-v1' and o['data'] in catalog('hero_flags'):
                continue  # Rally markers are not active effects or combat units.
            if self.scenario.get('policy_input_encoding')=='typed-entities-v1' and o['data'] in catalog('alliance_portal'):
                continue  # Deployment UI marker; actual released troops are observed separately.
            # Static decor/hero flags expose no new runtime secrets; dynamic characters,
            # projectiles and effects are included once created in active object arrays.
            category='building' if family==1 else 'trap' if family==12 else 'unit' if o['kind']==1 else 'effect'
            if self.scenario.get('policy_input_encoding')=='typed-entities-v1':
                from .entity_schema import table_for
                table=table_for(o['data'])
                mapping={'buildings':'building','traps':'trap','characters':'unit','heroes':'unit',
                         'pets':'unit','guardians':'unit','obstacles':'obstacle','spells':'effect','projectiles':'effect'}
                if table not in mapping:raise ValueError('Unverified world object category: '+table)
                category=mapping[table]
            if category=='effect' and o['kind'] in (0,10):continue
            rows.append(self._row(o,o['data'],o['x_raw']/512,o['y_raw']/512,o.get('level'),
                                  o.get('team'),category,_footprint(o['data'],o.get('level')),key,frame))
        if native is not None:
            for key,last in self.seen_traps.items():
                if key in runtime:continue
                spent=dict(last,runtime_present=False,trap_spent=True,runtime_effects=[])
                rows.append(self._row(spent,spent['data'],spent['x_raw']/512,spent['y_raw']/512,
                                      spent.get('level'),spent.get('team'),'trap',_footprint(spent['data'],spent.get('level')),key,frame))
        if phase=='draft':
            # Visible defending heroes are public even before runtime construction.
            for o in self.context['target'].get('visible_defending_heroes',[]):
                x,y=o['position_tiles'];rows.append(self._row({},o['type_id'],x,y,o.get('level'),1,'unit',[1,1],None,frame))
        if not compact_draft:
            for r in rows:
                x,y=r['position'];cx,cy=math.floor(x),math.floor(y)
                if r['category'] in ('building','obstacle'):
                    ch=4 if r['category']=='building' else 6
                    if r['hp'] is None or r['hp']>0:
                        _rect(grid,ch,x,y,*r['footprint'])
                        if r['type_id']==1000010:_rect(grid,5,x,y,*r['footprint'])
                    if r['category']=='building' and r['hp'] is not None:
                        _rect(grid,18,x,y,*r['footprint'],r['hp']/max(1,r['max_hp'] or 1))
                        _rect(grid,19,x,y,*r['footprint'])
                if not (0<=cx<SIZE and 0<=cy<SIZE):continue
                grid[20,cy,cx]+=1
                if r['category']=='unit' and (r['hp'] is None or r['hp']>0):
                    side=0 if r['team']==0 else 1 if r['team']==1 else 2
                    grid[7+side,cy,cx]+=1
                    if r['hp'] is not None:grid[10+side,cy,cx]+=r['hp']/1000;grid[13,cy,cx]+=1
                if r['level'] is not None:grid[14,cy,cx]+=r['level']/100;grid[15,cy,cx]+=1
                if r['category']=='trap':grid[16,cy,cx]+=1
                if r['category']=='effect':grid[17,cy,cx]+=1
        items=self._items(frame,rows,native,phase,legacy_features=not compact_draft)
        if compact_draft:
            return dict(phase='draft',entities=rows,items=items,resources=[],
                native_positions=self.native_positions,position_subdivisions=self.position_subdivisions,
                position_grid_size=[self.position_size,self.position_size])
        resources=self._resources(items,rows,mask,frame,native) if phase=='battle' else []
        profile=self.context['attack_options'];cap=profile['capacities']
        global_features=[profile['townhall_level']/18,self.context['target']['townhall_level']/18,
            (frame or {}).get('step',0)*.016/180,(frame or {}).get('destruction',0)/100,
            float((frame or {}).get('ended',False)),cap['army_housing']/400,cap['spell_housing']/20,
            cap['hero_slots']/4,previous_ticks/240,float(phase=='draft'),
            float(self.context['target']['reinforcements']['knowledge']=='scouted'),
            sum(i['remaining'] or 0 for i in items if i['kind']=='troop')/400]
        global_features += self.history_features()
        result={'schema_version':NATIVE_SCHEMA if self.native_positions else SCHEMA,'coordinate_system':dict(units_per_tile=512,grid_size=[SIZE,SIZE],cell_center_offset=0 if self.native_positions else .5/self.position_subdivisions,position_pitch=1/512 if self.native_positions else 1/self.position_subdivisions,parent_region_pitch=1/self.position_subdivisions,integer_offset_size=256 if self.native_positions else None,raw_bounds=(native or {}).get('raw_bounds',[SIZE*512,SIZE*512])),'native_positions':self.native_positions,'position_grid_size':[self.position_size,self.position_size],'position_subdivisions':self.position_subdivisions,'phase':phase,'grid':grid,'channels':CHANNELS,
                'entities':rows,'items':items,'global':np.array(global_features,np.float32),
                'resources':resources,'availability':{'native_placement':native is not None,
                'native_unit_team':True,'native_unit_level':True,'attack_targets':False,
                'exact_spell_lifetime':False,'all_command_preconditions':False},
                'reinforcements':self.context['target']['reinforcements']}
        result['attack_configuration'] = self.attack_configuration
        attributes=[r for r in self.configuration_attributes if r['attribute']!='public_direction']
        if phase=='battle':
            attributes=[r for r in attributes if r['attribute'] not in ('capacity_granted','capacity_remaining')]
            attributes+=capacity_attributes(profile,selected_capacity_usage(items))
        attributes.append(attribute('battle_rules',[self.scenario.get('max_steps',16000)/16000,
            float(self.scenario.get('battle_mode','direct')=='direct'),self.position_subdivisions/2,float(self.native_positions)]))
        if native is not None:
            remaining=native.get('battle_remaining_seconds');stars=native.get('stars')
            attributes.append(attribute('battle_progress',[remaining/180 if remaining is not None else None,stars/3 if stars is not None else None]))
            for entity in native.get('entities',[]):
                if entity.get('team')==0 and entity['data']//1000000==28:
                    attributes.append(attribute('hero_runtime',[entity.get('ability_ready'),entity.get('ability_may_become_ready'),entity.get('ability_used')],subject=entity['data']))
        if frame is not None:
            for command in self.command_history:
                kind=command.get('kind')
                if command.get('result')!=0 or kind not in ('spell','ability','unload'):continue
                clock=command.get('clock')
                age=max(0,frame.get('clock',frame['step'])-clock)*.016/180 if clock is not None else None
                attributes.append(attribute(kind+'_history',[
                    command['x']/SIZE if 'x' in command else None,
                    command['y']/SIZE if 'y' in command else None,age,
                    float(command.get('source')=='donated')],subject=command.get('data',0)))
        for item in items:
            if item['kind'] in ('troop','spell','hero','siege') and (phase=='draft' or item['selected']):
                attributes.extend(nominal_attributes(item['type_id'],item['level'],item['source']=='donated'))
        result['configuration_attributes']=attributes
        from .building_properties import attach_properties
        result['entity_properties']=attach_properties(rows)
        accepted=[c.get('clock') for c in self.command_history if c.get('result')==0 and c.get('clock') is not None]
        result['control_age_seconds']=max(0,frame['step']-max(accepted))*.016 if frame is not None and accepted else None
        assert result['global'].shape==(GLOBAL_SIZE,)
        if self.scenario.get('policy_input_encoding')=='typed-entities-v1':
            from .entity_observation import build_fixed_observation
            result['typed_entities']=build_fixed_observation(self,result,frame,native,previous_ticks)
            if self.scenario.get('policy_entity_set_current',False):
                from .entity_draft_observation import current_battle_observation
                result['typed_entities']=current_battle_observation(result['typed_entities'])
            self.last_control_resources=result['resources']
        return result

    def history_features(self):
        """Public previous-action features, shared by cached draft observations."""
        last=self.last_action or {}
        features = [float(last.get('kind')==k) for k in KINDS]
        cell=last.get('cell');dx=last.get('offset_x',0)/256 if self.native_positions else 0;dy=last.get('offset_y',0)/256 if self.native_positions else 0
        features += [((cell%self.position_size)+dx)/self.position_size if cell is not None else 0, ((cell//self.position_size)+dy)/self.position_size if cell is not None else 0, COUNTS[last.get('count_index',0)]/8 if last else 0, float(cell is not None)]
        return features

    def _row(self,o,ident,x,y,level,team,category,footprint,key,frame):
        hp,maximum=o.get('hp_raw'),o.get('max_hp_raw')
        previous=self.previous_positions.get(key) if key is not None else None
        step=(frame or {}).get('step',0)
        velocity=[0.,0.];motion_known=False
        if previous is not None and step>previous[2]:
            dt=(step-previous[2])*.016;velocity=[(x-previous[0])/dt,(y-previous[1])/dt];motion_known=True
        cached=self.motion_cache.get(key) if key is not None else None
        if cached is not None and cached[0]==step:
            velocity,motion_known=cached[1],cached[2]
        if key is not None:
            self.motion_cache[key]=(step,velocity,motion_known)
            if previous is None or step>previous[2]:self.previous_positions[key]=(x,y,step)
        f=[x/SIZE,y/SIZE,(x%1),(y%1),(level or 0)/100,float(level is not None),
           (hp or 0)/10000,(maximum or 0)/10000,(hp/maximum if hp is not None and maximum else 0),
           float(hp is not None and maximum is not None),float(team==0),float(team==1),float(team is not None),
           footprint[0]/10,footprint[1]/10,velocity[0]/32,velocity[1]/32,float(motion_known),
           float(o.get('ability_ready',False)),float('ability_ready' in o)]
        f += [float(category==k) for k in ('building','unit','trap','effect')]
        metadata=_entity_metadata_features(ident,level)
        f += [float(o.get('attack_mode',0)),float('attack_mode' in o),
              float(o.get('air_mode',False)),float('air_mode' in o),
              float(o.get('under_construction',False)),float(o.get('mini_level',0))/20] + list(metadata)
        return {'type_id':ident,'type_index':type_index(ident),'position':[x,y],'footprint':footprint,
                'category':category,'team':team,'level':level,'hp':hp,'max_hp':maximum,
                'reference':key,
                **({'attack_targets':o['attack_targets']} if 'attack_targets' in o else {}),
                **{k:o[k] for k in ('hp_status','runtime_present','runtime_effects','lifetime_remaining_ticks','effect_remaining_ms','effect_age_ticks','trap_triggered','trap_spent') if k in o},
                **({'building_configuration':{k:o[k] for k in ('gear','attack_mode','attack_mode_war','mini_level','weapon_level','aim_angle','guardian') if k in o}} if category=='building' else {}),
                **({'is_clone':o['is_clone']} if 'is_clone' in o else {}),
                'ability_ready':o.get('ability_ready'),
                **{k:o[k] for k in ('ability_may_become_ready','ability_used') if k in o},
                'aim_angle':o.get('aim_angle'),'features':f}

    def _items(self,frame,rows,native,phase,*,legacy_features=True):
        inventory={o['data']:o for o in (frame or {}).get('inventory',[])}
        # Index each live observation once instead of scanning all entities and
        # accepted commands separately for every available inventory option.
        deployed_ids={r['type_id'] for r in rows if r['team']==0 and r['category']=='unit'}
        selected_counts={};donated_counts={};accepted_by_type={};donations={}
        for group in ('army','spells','heroes'):
            for option in self.scenario.get(group,[]):selected_counts.setdefault(option['data'],option['count'])
        for option in self.scenario.get('attacker',{}).get('alliance_units',[]):
            donated_counts.setdefault(option['id'],option['cnt'])
        for donation in (native or {}).get('donations',[]):donations.setdefault(donation['data'],donation)
        donation_used=False
        for command in self.command_history:
            if command.get('result')==0:
                accepted_by_type.setdefault(command.get('data'),[]).append(command)
                donation_used |= command.get('kind')=='reinforcement' or command.get('source')=='donated'
        items=[]
        for group in ('army','spells','heroes','reinforcements'):
            for option in self.context['attack_options'][group]:
                ident=option['type_id'];family=ident//1000000
                meta=_meta(ident)
                kind='hero' if family==28 else 'spell' if family==26 else 'siege' if meta and meta['base'].get('ProductionBuilding')=='Siege Workshop' else 'troop'
                actual=inventory.get(ident)
                selected=(selected_counts if group!='reinforcements' else donated_counts).get(ident,0)
                deployed=ident in deployed_ids
                accepted=accepted_by_type.get(ident,[])
                remaining=actual['count'] if actual is not None and group!='reinforcements' else selected
                if kind=='hero':remaining=int(selected>0 and not deployed and not any(c.get('kind')=='hero' for c in accepted))
                if group=='reinforcements':
                    donation=donations.get(ident)
                    remaining=donation['count'] if donation is not None else (0 if donation_used else selected)
                if phase=='draft':
                    remaining=option.get('available_count') or 0
                    selected=0
                source='donated' if group=='reinforcements' else 'army'
                f=[option['level']/100,remaining/400,selected/400,float(deployed),float(source=='donated'),option.get('housing',0)/50]
                f += [float(kind==k) for k in ('troop','spell','hero','siege')]
                f += [float(option.get('available_count') is None),(option.get('available_count') or 0)/400]
                items.append(dict(type_id=ident,type_index=type_index(ident),kind=kind,source=source,
                                  level=option['level'],remaining=remaining,selected=selected,features=f))
        assigned=dict(zip(self.scenario.get('attacker',{}).get('character_item_equipped_characters',[])[::2],self.scenario.get('attacker',{}).get('character_item_equipped_characters',[])[1::2])) if phase=='battle' else {}
        for option in self.context['attack_options']['equipment']:
            items.append(dict(type_id=option['type_id'],type_index=type_index(option['type_id']),
                kind='equipment',source='army',level=option['level'],remaining=0,selected=int(option['type_id'] in assigned),
                context_type_index=type_index(assigned[option['type_id']]) if option['type_id'] in assigned else 0,
                features=[option['level']/100,0.,0.,float(option['type_id'] in assigned),0.,0.,0.,0.,0.,0.,0.,0.]))
        avatar = self.scenario.get('attacker', {}) if phase == 'battle' else {}
        pet_owners = dict(zip(avatar.get('pets', [])[1::2], avatar.get('pets', [])[::2]))
        for option in self.context['attack_options'].get('pets', []):
            ident = option['type_id']; owner = pet_owners.get(ident)
            items.append(dict(type_id=ident, type_index=type_index(ident), kind='pet', source='army',
                level=option['level'], remaining=0, selected=int(owner is not None),
                context_type_index=type_index(owner or 0),
                features=[option['level']/100,0.,0.,float(owner is not None),0.,0.,0.,0.,0.,0.,0.,0.]))
        castle=self.context['target']['reinforcements'];caps=castle['potential_capacity']
        items.append(dict(type_id=1000014,type_index=type_index(1000014),kind='target-castle',source='defender',
            remaining=0,selected=0,features=[caps['troop_housing']/100,caps['spell_housing']/20,caps['siege_housing']/4,0.,-1.,0.,0.,0.,0.,0.,0.,0.]))
        for u in castle['units'] or []:
            items.append(dict(type_id=u['type_id'],type_index=type_index(u['type_id']),kind='scouted-garrison',source='defender',remaining=0,selected=0,
                features=[(u['level'] or 0)/100,(u['count'] or 0)/400,0.,float(u['level'] is not None),-1.,float(u['count'] is not None),0.,0.,0.,0.,0.,0.]))
        if not legacy_features:return items
        options={(o['type_id'],'donated' if group=='reinforcements' else 'army'):o for group in ('army','spells','heroes','reinforcements','equipment')
                 for o in self.context['attack_options'][group]}
        for item in items:
            option=options.get((item['type_id'],item['source']),{})
            meta=_meta(item['type_id']) if item['kind']=='hero' else None
            item['configuration_features']=item_features(item,self.attack_configuration,option,
                has_alt_mode=bool(meta and level_value(meta,0,'HasAltMode','FALSE')=='TRUE'),battle=phase=='battle')
        return items

    def _resources(self,items,rows,mask,frame,native):
        weights=[2.**(-i-1) for i in range(len(self.wait_ticks))]
        weights[-1]+=1.-sum(weights)
        resources=[]
        for ticks,weight in zip(self.wait_ticks,weights):
            features=[0.]*ITEM_SIZE
            features[-1]=math.log2(ticks/8)/8
            resources.append(dict(kind='wait',type_id=0,type_index=0,spatial=False,features=features,
                wait_ticks=ticks,logit_bias=math.log(weight),count_mask=[True,False,False,False]))
        if frame['ended']:return []
        def add(kind,item,spatial,legal=None):
            counts=[n<=item['remaining'] for n in COUNTS] if kind=='troop' else [True,False,False,False]
            if spatial and not legal.any():return
            resources.append(dict(kind=kind,type_id=item['type_id'],type_index=item['type_index'],
                source=item['source'],level=item.get('level'),spatial=spatial,features=item['features'],count_mask=counts,
                **({'position_mask':legal} if spatial else {})))
        selection=deployment_selection(self.scenario)
        donation_added=False
        donation_slots={};slot=0
        for d in (native or {}).get('donations',[]):
            meta=_meta(d['data'])
            if meta and meta['base'].get('ProductionBuilding')=='Siege Workshop' and d['count']>0:
                donation_slots[d['data']]=slot;slot+=d['count']
        deployment_used=deployment_lock(self.command_history) is not None

        for item in items:
            kind=item['kind']
            if kind == 'pet':continue  # Pets deploy with their hero, never as independent troops.
            if item['remaining']>0 and not (kind=='siege' and deployment_used):
                if item['source']=='donated' and kind not in ('siege','spell'):
                    if selection['flag'] and not deployment_used and not donation_added and (native or {}).get('reinforcement_ready',True):
                        castle=dict(item,type_id=16000000,type_index=0)
                        add('reinforcement',castle,True,mask);donation_added=True
                else:
                    add(kind,item,True,np.ones((self.position_size,self.position_size),bool) if kind=='spell' else mask)
                    if kind=='siege' and item['source']=='donated' and resources[-1]['kind']=='siege':
                        resources[-1]['slot']=donation_slots.get(item['type_id'],0)
            if kind=='hero' and item['selected']>0:
                ready=any(r['type_id']==item['type_id'] and r['team']==0 and r['hp'] is not None and r['hp']>0 and r.get('ability_ready') for r in rows)
                if ready:add('ability',item,False)
            if kind=='siege' and item['selected']>0:
                live=any(r['type_id']==item['type_id'] and r['category']=='unit' and r['team']==0 and (r['hp'] is None or r['hp']>0) for r in rows)
                unloaded=any(c.get('kind')=='unload' and c.get('data')==item['type_id'] and c.get('result')==0 for c in self.command_history)
                if live and not unloaded:add('unload',item,False)
        return resources

def group_of(ident):return 'building' if ident//1000000==1 else 'obstacle'

def native_actions(observation, action):
    ri=action['resource'];resources=observation['resources']
    if isinstance(ri,bool) or not isinstance(ri,int) or not 0<=ri<len(resources):raise ValueError('Invalid resource')
    r=resources[ri];kind=r['kind']
    if kind=='wait':return []
    a={'kind':kind,'data':r['type_id']}
    if r.get('source')=='donated':
        a['source']='donated'
        if kind=='siege':a['slot']=r.get('slot',0)
    if r['spatial']:
        cell=action.get('cell');
        if isinstance(cell,bool) or not isinstance(cell,int) or not 0<=cell<r['position_mask'].size:raise ValueError('Invalid cell')
        width=r['position_mask'].shape[-1]
        y,x=divmod(cell,width)
        if not r['position_mask'][y,x]:raise ValueError('Masked deployment cell')
        subdivisions=observation.get("position_subdivisions",1)
        if observation.get('native_positions',False):
            offsets=[action.get(k) for k in ('offset_x','offset_y')]
            if any(type(v) is not int or not 0<=v<256 for v in offsets):raise ValueError('Native offsets must be integers in [0,255]')
            a.update(x=(x*256+offsets[0])/512,y=(y*256+offsets[1])/512)
        else:a.update(x=(x+.5)/subdivisions,y=(y+.5)/subdivisions)
    ci=action.get('count_index',0)
    if isinstance(ci,bool) or not isinstance(ci,int) or not 0<=ci<len(COUNTS) or not r['count_mask'][ci]:raise ValueError('Invalid deployment count')
    return [dict(a) for _ in range(COUNTS[ci] if kind=='troop' else 1)]


def serialize_observation(observation):
    """JSON-safe public envelope; keeps all entity rows and every grid cell."""
    if isinstance(observation,np.ndarray):return observation.tolist()
    if isinstance(observation,dict):return {k:serialize_observation(v) for k,v in observation.items()}
    if isinstance(observation,(list,tuple)):return [serialize_observation(v) for v in observation]
    if isinstance(observation,np.generic):return observation.item()
    return observation


def position_shape(observation):
    shape=observation.get("position_grid_size")
    return tuple(shape if shape is not None else observation["grid"].shape[-2:])
