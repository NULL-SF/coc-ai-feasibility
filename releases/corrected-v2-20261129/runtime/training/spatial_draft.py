"""Autoregressive legal army planning over all supplied options, including gear."""
from copy import deepcopy
from coc_battle import validate_army_plan
from coc_battle.spatial import SpatialObserver,COUNTS,type_index
from full_configuration import equipment_options
from original_data_catalog import record
from original_data_catalog import level_value
from coc_battle.attack_configuration import item_features, capacity_attributes, attribute


def _key(group,option):
    if group=='heroes':return 'hero_slots',1
    if group=='spells':return 'spell_housing',option['housing']
    if group=='army':return ('own_siege_count',1) if option['siege'] else ('army_housing',option['housing'])
    return ('reinforcement_spell_housing',option['housing']) if option['type_id']//1000000==26 else ('reinforcement_siege_count',1) if option['siege'] else ('reinforcement_housing',option['housing'])

class DraftBuilder:
    def __init__(self,scenario,profile,*,cache_observation=True,legacy_fields=False,compact_input=True):
        if scenario.get('policy_entity_set_draft',False):
            # Draft has its own typed adapter; v1's adapter is combat-only.
            scenario=deepcopy(scenario);scenario.pop('policy_input_encoding',None)
        self.compact_input=bool(compact_input and scenario.get('policy_entity_set_draft',False) and not legacy_fields)
        self.observer=SpatialObserver(scenario,profile,legacy_configuration=not self.compact_input);self.profile=self.observer.context['attack_options']
        self.selected={g:{} for g in ('army','spells','heroes','reinforcements')};self.gear={};self.modes={};self.last=None
        self.pets={}
        self.used={k:0 for k in self.profile['capacities']};self.done=False
        self.compatible={}
        self.legacy_fields=legacy_fields
        self.cache_observation=cache_observation;self._base_observation=None
        owned={o['type_id']:o for o in self.profile['equipment']}
        for h in self.profile['heroes']:
            opts=equipment_options(self.profile['townhall_level'],dict(data=h['type_id'],level=h['level'],name=record('heroes',h['type_id'])['name']))
            self.compatible[h['type_id']]=[o['data'] for o in opts if o['data'] in owned and owned[o['data']]['level']<=o['level']]

    def observation(self):
        if self.done:raise ValueError('Draft already finalized')
        typed_only=self.observer.scenario.get('policy_entity_set_draft',False) and not self.legacy_fields
        if self.cache_observation:
            if self._base_observation is None:self._base_observation=self.observer.build(phase='draft',compact_draft=self.compact_input)
            o=dict(self._base_observation)
            # Maps and entities stay immutable throughout planning. Inventory and
            # global arrays are owned by each PPO observation.
            o['items']=[dict(item,features=list(item['features'])) for item in o['items']]
            if not typed_only:
                o['global']=o['global'].copy()
                o['global'][12:]=self.observer.history_features()
        else:o=self.observer.build(phase='draft',compact_draft=self.compact_input)
        resources=[];items={(i['type_id'],i['source']):i for i in o['items']}
        pending=next((h for h in self.selected['heroes'] if len(self.gear.get(h,[]))<2),None)
        pending_mode=next((h for h in self.selected['heroes'] if h not in self.modes and
                          level_value(record('heroes',h),0,'HasAltMode','FALSE')=='TRUE'),None)
        pending_pet=next((h for h in self.selected['heroes'] if h not in self.pets),None) if self.profile.get('pets') else None
        if pending is not None:
            for ident in self.compatible[pending]:
                if ident in self.gear.get(pending,[]):continue
                item=items[(ident,'army')]
                resources.append(dict(kind='ability',type_id=ident,type_index=type_index(ident),spatial=False,
                    level=item['level'],features=item['features'],count_mask=[True,False,False,False],draft_group='equipment',hero_type_id=pending))
        elif pending_mode is not None:
            item=items[(pending_mode,'army')]
            for mode in (0,1):
                features=list(item['features']);features[-1]=(mode+1)/2
                resources.append(dict(kind='ability',type_id=pending_mode,type_index=type_index(pending_mode),
                    source='army',spatial=False,level=item['level'],features=features,
                    count_mask=[True,False,False,False],draft_group='hero_mode',hero_type_id=pending_mode,hero_mode=mode))
        elif pending_pet is not None:
            resources.append(dict(kind='wait',type_id=0,type_index=0,spatial=False,features=[0.]*12,
                count_mask=[True,False,False,False],draft_group='pet_skip',hero_type_id=pending_pet))
            for option in self.profile['pets']:
                ident=option['type_id']
                if ident in self.pets.values():continue
                item=items[(ident,'army')]
                resources.append(dict(kind='ability',type_id=ident,type_index=type_index(ident),spatial=False,
                    level=item['level'],features=item['features'],count_mask=[True,False,False,False],
                    draft_group='pets',hero_type_id=pending_pet))
        else:
            if self.selected['army']:
                resources.append(dict(kind='wait',type_id=0,type_index=0,spatial=False,features=[0.]*12,
                    count_mask=[True,False,False,False],draft_group='finish'))
            for group in ('army','spells','heroes','reinforcements'):
                for option in self.profile[group]:
                    ident=option['type_id'];selected=self.selected[group].get(ident,0);key,space=_key(group,option)
                    remaining=self.profile['capacities'][key]-self.used[key]
                    available=option['available_count']
                    maximum=remaining//max(1,space)
                    # Choose the one machine that will actually enter battle.
                    # Own and donated siege inventories share this draft limit.
                    if option.get('siege',False):
                        maximum=min(maximum,1-self.used.get('own_siege_count',0)-self.used.get('reinforcement_siege_count',0))
                    if group=='army':
                        from offense_options import super_rules,global_number
                        supers=super_rules()
                        if ident in supers and not selected and sum(t in supers for t in self.selected['army']) >= self.profile.get('super_troop_limit',global_number('MAX_ACTIVE_SUPER_LICENCES')):
                            continue
                    if available is not None:maximum=min(maximum,available-selected)
                    if group=='heroes':
                        maximum=min(maximum,1-selected)
                        if len(self.compatible.get(ident,[]))<2:continue
                    if maximum<=0:continue
                    item=items[(ident,'donated' if group=='reinforcements' else 'army')]
                    item['features'][1]=maximum/400
                    mask=[count<=maximum for count in COUNTS]
                    resources.append(dict(kind=item['kind'],type_id=ident,type_index=type_index(ident),spatial=False,
                        level=item['level'],features=list(item['features']),count_mask=mask,draft_group=group))
        for group in self.selected:
            source='donated' if group=='reinforcements' else 'army'
            for ident,count in self.selected[group].items():
                if (ident,source) in items:
                    items[(ident,source)]['features'][2]=count/400
                    items[(ident,source)]['selected']=count
        for hero,ident in self.pets.items():
            if ident is not None:
                items[(ident,'army')]['selected']=1
                items[(ident,'army')]['context_type_index']=type_index(hero)
        if typed_only:
            # Typed state reads selected counts/gear directly; legacy feature
            # vectors and duplicate capacity/global fields are not consumed.
            for ident_list in self.gear.values():
                for ident in ident_list:items[(ident,'army')]['selected']=1
        else:
            config=deepcopy(o['attack_configuration']);config['lineup']=list(self.selected['heroes'])
            config['modes']=dict(self.modes);config['slots']={}
            for hero,ident_list in self.gear.items():
                for slot,ident in enumerate(ident_list):
                    item=items[(ident,'army')];item['features'][3]=1.;item['selected']=1
                    item['context_type_index']=type_index(hero);config['slots'][ident]=slot
            for item in o['items']:
                group='pets' if item['kind']=='pet' else 'equipment' if item['kind']=='equipment' else 'reinforcements' if item['source']=='donated' else 'heroes' if item['kind']=='hero' else 'spells' if item['kind']=='spell' else 'army'
                option=next((v for v in self.profile.get(group,[]) if v['type_id']==item['type_id']),{})
                item['configuration_features']=item_features(item,config,option,
                    has_alt_mode=item['kind']=='hero' and level_value(record('heroes',item['type_id']),0,'HasAltMode','FALSE')=='TRUE',battle=True)
            # Candidate gear has a unique pending recipient even before selection.
            if pending is not None:
                for ident in self.compatible[pending]:
                    if ident not in self.gear.get(pending,[]):items[(ident,'army')]['context_type_index']=type_index(pending)
            config['features']=list(config['features']);config['features'][10]=len(config['lineup'])/4
            o['attack_configuration']=config
            o['configuration_attributes']=[r for r in o['configuration_attributes'] if r['attribute'] not in ('capacity_granted','capacity_remaining')]
            o['configuration_attributes']+=capacity_attributes(self.profile,self.used)
            if pending is not None:o['configuration_attributes'].append(attribute('draft_pending_equipment',[len(self.gear.get(pending,[]))/2],subject=pending))
            if pending_mode is not None:o['configuration_attributes'].append(attribute('draft_pending_mode',[1.],subject=pending_mode))
            # Capacity remaining is explicit, distinct from initially granted capacity.
            o['global'][5]=(self.profile['capacities']['army_housing']-self.used['army_housing'])/400
            o['global'][6]=(self.profile['capacities']['spell_housing']-self.used['spell_housing'])/20
            o['global'][7]=(self.profile['capacities']['hero_slots']-self.used['hero_slots'])/4
        o['resources']=resources
        if not resources:raise ValueError('No completable army plan in supplied options')
        if self.observer.scenario.get('policy_entity_set_draft', False):
            from coc_battle.entity_draft_observation import build_draft_observation
            o['typed_entities'] = build_draft_observation(self, o)
        return o

    def apply(self,observation,action):
        r=observation['resources'][action['resource']];ci=action['count_index']
        if not r['count_mask'][ci]:raise ValueError('Masked draft count')
        self.observer.last_action=dict(kind=r['kind'],**action)
        group=r['draft_group'];ident=r['type_id'];count=COUNTS[ci]
        if group=='finish':self.done=True;return
        if group=='equipment':self.gear.setdefault(r['hero_type_id'],[]).append(ident);return
        if group=='hero_mode':self.modes[r['hero_type_id']]=r['hero_mode'];return
        if group in ('pets','pet_skip'):
            self.pets[r['hero_type_id']]=ident if group=='pets' else None;return
        option=next(o for o in self.profile[group] if o['type_id']==ident)
        key,space=_key(group,option);self.used[key]+=space*count
        self.selected[group][ident]=self.selected[group].get(ident,0)+count

    def plan(self):
        result={'schema_version':'coc-army-plan-v1',**{g:[dict(type_id=i,count=n) for i,n in v.items()] for g,v in self.selected.items()},
                'equipment':[dict(hero_type_id=h,item_type_ids=ids) for h,ids in self.gear.items()],
                'hero_modes':[dict(hero_type_id=h,mode=mode) for h,mode in self.modes.items()]}
        if 'pets' in self.profile:
            result['pets']=[dict(hero_type_id=h,pet_type_id=ident) for h,ident in self.pets.items() if ident is not None]
        return validate_army_plan(result,self.profile)


def _planning_observation(builder,minimum_army_fraction,minimum_spell_fraction,require_heroes):
    obs=builder.observation()
    # Optional search prior: finish after filling the requested share of
    # available capacity. Keep finish if no relevant addition fits.
    needs=[]
    if builder.used['army_housing']<minimum_army_fraction*builder.profile['capacities']['army_housing']:needs.append('army')
    if builder.used['spell_housing']<minimum_spell_fraction*builder.profile['capacities']['spell_housing']:needs.append('spells')
    if require_heroes and builder.used['hero_slots']<builder.profile['capacities']['hero_slots']:needs.append('heroes')
    if any(r['draft_group'] in needs for r in obs['resources']):
        keep=[i for i,r in enumerate(obs['resources']) if r['draft_group']!='finish']
        obs['resources']=[obs['resources'][i] for i in keep]
        if 'typed_entities' in obs:
            payload=dict(obs['typed_entities'])
            payload['operations']=[payload['operations'][i] for i in keep]
            obs['typed_entities']=payload
    return obs


def sample_plan(model,scenario,profile,*,greedy=False,minimum_army_fraction=0.,minimum_spell_fraction=0.,require_heroes=False):
    builder=DraftBuilder(scenario,profile);hidden=None;steps=[]
    from .observation_transport import prepare_entity_set_draft
    world_cache={}
    # Every non-finish action consumes finite capacity or one of two gear slots.
    maximum=sum(builder.profile['capacities'].values())+4*builder.profile['capacities']['hero_slots']+2
    for _ in range(maximum):
        obs=_planning_observation(builder,minimum_army_fraction,minimum_spell_fraction,require_heroes)
        obs=prepare_entity_set_draft(obs,world_cache)
        action,lp,value,hidden=model.act(obs,hidden,greedy=greedy)
        builder.apply(obs,action)
        steps.append(dict(observation=obs,action=action,log_prob=lp,value=value,ticks=1,reward=0.,terminated=builder.done))
        if builder.done:return builder.plan(),steps
    # A full-capacity plan still needs its explicit finish decision.
    raise RuntimeError('Draft failed finite-capacity bound')


def sample_plans(model,tasks,*,cache_features=False,greedy=False,minimum_army_fraction=0.,minimum_spell_fraction=0.,require_heroes=False,generators=None):
    """Batch independent legal drafts; keep each plan's recurrent state and PPO steps."""
    builders=[DraftBuilder(s,p) for s,p in tasks]
    if generators is not None and len(generators)!=len(tasks):raise ValueError('One RNG generator is required per draft')
    hiddens=[None]*len(tasks);steps=[[] for _ in tasks];results=[None]*len(tasks)
    limits=[sum(b.profile['capacities'].values())+4*b.profile['capacities']['hero_slots']+2 for b in builders]
    active=list(range(len(tasks)));static=None
    from .observation_transport import prepare_entity_set_draft
    world_cache={}
    if active and cache_features:
        static=model.backbone.encode_static_draft([builder.observation() for builder in builders])
    while active:
        observations=[_planning_observation(builders[i],minimum_army_fraction,minimum_spell_fraction,require_heroes) for i in active]
        observations=[prepare_entity_set_draft(obs,world_cache) for obs in observations]
        kwargs={'static_draft':(static[0][active],static[1][active])} if static is not None else {}
        if generators is not None:kwargs['generators']=[generators[i] for i in active]
        outputs=model.act_batch(observations,[hiddens[i] for i in active],greedy=greedy,**kwargs)
        pending=[]
        for i,obs,(action,lp,value,hidden) in zip(active,observations,outputs):
            builder=builders[i];hiddens[i]=hidden;builder.apply(obs,action)
            steps[i].append(dict(observation=obs,action=action,log_prob=lp,value=value,ticks=1,reward=0.,terminated=builder.done))
            if builder.done:results[i]=(builder.plan(),steps[i])
            elif len(steps[i])>=limits[i]:raise RuntimeError('Draft failed finite-capacity bound')
            else:pending.append(i)
        active=pending
    return results
