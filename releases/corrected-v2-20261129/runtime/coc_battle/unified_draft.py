"""Interleaved permanent army/configuration actions, using actual account options."""
from copy import deepcopy
from .unified_actions import PROTOCOL,leaf,token,resolve
from .entity_observation import node,public_definition
from .entity_schema import attr,registry_manifest
from .entity_draft_observation import build_draft_observation
from .army_plan import validate_army_plan
from training.spatial_draft import DraftBuilder,_key
from original_data_catalog import record,level_value
from offense_options import super_rules,global_number


class UnifiedDraft:
    def __init__(self,scenario,profile):
        scenario=dict(scenario,policy_entity_set_draft=True,policy_position_subdivisions=2,policy_native_positions=True)
        self.builder=DraftBuilder(scenario,profile)
        self.revision=0

    @property
    def done(self):return self.builder.done

    def observation(self):
        b=self.builder
        if b.done:raise ValueError('Draft already finalized')
        if not hasattr(self,'_base_observation'):self._base_observation=b.observer.build(phase='draft',compact_draft=True)
        base=dict(self._base_observation,items=[dict(x) for x in self._base_observation['items']])
        items={(x['type_id'],x['source']):x for x in base['items']}
        for group,values in b.selected.items():
            source='donated' if group=='reinforcements' else 'army'
            for ident,count in values.items():items[ident,source]['selected']=count
        for ids in b.gear.values():
            for ident in ids:items[ident,'army']['selected']=1
        for hero,pet in b.pets.items():
            if pet is not None:items[pet,'army'].update(selected=1)
        base['resources']=[]
        typed=build_draft_observation(b,base)
        actions=[]
        def representation(ident,source='army'):
            item=items[ident,source]
            return node(ident,'resource',attributes=[attr('level',item['level']),attr('source',category='source:'+source),attr('selected',item.get('selected',0))],children=[public_definition(ident,item['level'])])
        for group in ('army','spells','heroes','reinforcements'):
            for option in b.profile[group]:
                ident=option['type_id'];key,space=_key(group,option);selected=b.selected[group].get(ident,0)
                maximum=(b.profile['capacities'][key]-b.used[key])//max(space,1)
                if option.get('available_count') is not None:maximum=min(maximum,option['available_count']-selected)
                if group=='heroes':maximum=min(maximum,1-selected)
                if option.get('siege'):maximum=min(maximum,1-b.used.get('own_siege_count',0)-b.used.get('reinforcement_siege_count',0))
                if group=='army' and ident in super_rules() and not selected and sum(i in super_rules() for i in b.selected['army'])>=b.profile.get('super_troop_limit',global_number('MAX_ACTIVE_SUPER_LICENCES')):continue
                if maximum<1:continue
                source='donated' if group=='reinforcements' else 'army'
                op='select_hero' if group=='heroes' else 'add_siege' if option.get('siege') else 'add_spell' if ident//1000000==26 else 'add_troop'
                fields=[token('hero',ident,representation(ident))] if group=='heroes' else [token('source',source),token('resource',ident,representation(ident,source))]
                actions.append(leaf(op,fields,maximum=int(maximum),quantity=op in ('add_troop','add_spell'),group=group,type_id=ident))
        # Equipment/pet first, owner second; legal leaves guarantee every prefix completes.
        for equipment in b.profile['equipment']:
            ident=equipment['type_id']
            for hero in b.selected['heroes']:
                if ident in b.compatible[hero] and len(b.gear.get(hero,[]))<2 and ident not in b.gear.get(hero,[]):
                    actions.append(leaf('set_equipment',[token('equipment',ident,representation(ident)),token('hero',hero,representation(hero))],type_id=ident,hero=hero))
        used_pets=set(b.pets.values())
        for pet in b.profile.get('pets',[]):
            ident=pet['type_id']
            if ident in used_pets:continue
            for hero in b.selected['heroes']:
                if hero not in b.pets:actions.append(leaf('set_pet',[token('pet',ident,representation(ident)),token('hero',hero,representation(hero))],type_id=ident,hero=hero))
        for hero in b.selected['heroes']:
            if hero not in b.modes and level_value(record('heroes',hero),0,'HasAltMode','FALSE')=='TRUE':
                for mode in (0,1):actions.append(leaf('set_hero_mode',[token('hero',hero,representation(hero)),token('mode',mode)],hero=hero,mode=mode))
        if any(b.selected.values()):actions.append(leaf('start_attack'))
        if not actions:raise ValueError('No legal resource or start action')
        return dict(protocol=PROTOCOL,phase='draft',revision=self.revision,typed_entities=typed,
                    legal_actions=actions,configuration=self.raw_plan(),command_budget=0,pending=[],
                    context=dict(townhall=b.profile['townhall_level'],used=dict(b.used),capacities=dict(b.profile['capacities']),super_troop_limit=b.profile.get('super_troop_limit',2),active_super_types=sum(i in super_rules() for i in b.selected['army'])))

    def apply(self,observation,action):
        if observation['revision']!=self.revision or self.done:raise ValueError('Stale draft action')
        x=resolve(observation,action);op=x['choices'][0]['value'];v=x['execution'];b=self.builder
        if op=='start_attack':
            validate_army_plan(self.raw_plan(),b.profile);b.done=True
        elif op=='set_equipment':b.gear.setdefault(v['hero'],[]).append(v['type_id'])
        elif op=='set_pet':b.pets[v['hero']]=v['type_id']
        elif op=='set_hero_mode':b.modes[v['hero']]=v['mode']
        else:
            group=v['group'];ident=v['type_id'];option=next(o for o in b.profile[group] if o['type_id']==ident)
            n=action['quantity'] if x['field_active']['quantity'] else 1
            key,space=_key(group,option);b.used[key]+=n*space;b.selected[group][ident]=b.selected[group].get(ident,0)+n
        self.revision+=1

    def raw_plan(self):
        b=self.builder
        return dict(schema_version='coc-army-plan-v1',**{g:[dict(type_id=i,count=n) for i,n in v.items()] for g,v in b.selected.items()},
                    equipment=[dict(hero_type_id=h,item_type_ids=list(b.gear.get(h,[]))) for h in b.selected['heroes']],
                    pets=[dict(hero_type_id=h,pet_type_id=p) for h,p in b.pets.items() if p is not None],
                    hero_modes=[dict(hero_type_id=h,mode=m) for h,m in b.modes.items()])

    def plan(self):return validate_army_plan(self.raw_plan(),self.builder.profile)
