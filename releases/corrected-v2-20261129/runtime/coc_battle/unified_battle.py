"""Read native state, expose unified candidates, execute one structured action per original native tick."""
import numpy as np
from .spatial import SpatialObserver
from .entity_observation import node,public_definition
from .entity_schema import attr
from .entity_draft_observation import current_battle_observation
from .unified_actions import PROTOCOL,leaf,token,resolve,command,clean_execution

KINDS=dict(troop='deploy_troop',spell='cast_spell',hero='deploy_hero',siege='deploy_siege',
           reinforcement='deploy_reinforcements',ability='activate_hero_ability',unload='unload_siege')


class UnifiedBattle:
    def __init__(self,env,scenario,profile,plan,*,warmup_ticks=8,maximum_wait=2048,tick_unit=1):
        if type(warmup_ticks) is not int or warmup_ticks<0:raise ValueError('Invalid preparation duration')
        if type(tick_unit) is not int or tick_unit<1:raise ValueError('Invalid decision tick unit')
        self.tick_unit=tick_unit
        self.env=env;self.revision=0;self.profile=profile;self.plan=plan;self.maximum_wait=maximum_wait
        scenario=dict(scenario,policy_input_encoding='typed-entities-v1',policy_position_subdivisions=2,policy_native_positions=True)
        env.reset(scenario,attack_options=profile,army_plan=plan)
        if warmup_ticks:env.advance(warmup_ticks,[],endpoint_only=True)
        self.observer=SpatialObserver(env.initial_scenario,profile)

    def observation(self):
        env=self.env
        if env.frame['ended']:raise ValueError('Terminal battle has no actor observation')
        native=env.policy_state()
        budget=native.get('command_budget')
        if type(budget) is not int or budget<0:raise ValueError('Native command budget unavailable')
        raw=self.observer.build(env.frame,native)
        typed=current_battle_observation(raw['typed_entities'])
        # Old adapter builds only legacy operation nodes. The unified actor uses the signatures below.
        typed=dict(typed,operations=[])
        entities=[]
        for row,entity in zip(raw['entities'],typed['entities']):
            if row.get('is_clone'):
                from .runtime_observation import runtime_children
                # A mirror is an observed clone, not another equipped hero/pet owner.
                entity=dict(entity,attributes=list(entity['attributes'])+[attr('source',category='source:cloned')],
                            configuration=[public_definition(row['type_id'],row.get('level'))]+runtime_children(row))
            entities.append(entity)
        typed['entities']=entities
        context=dict(typed['context'])
        context['attributes']=[a for a in context['attributes'] if a['key']!='battle_mode']+[attr('battle_mode',5 if env.initial_scenario.get('battle_mode')=='clan_war' else 1,branch='static')]
        typed['context']=context
        actions=[]
        for index,r in enumerate(raw['resources']):
            kind=r['kind']
            if kind=='wait' or budget<1:continue
            op=KINDS[kind];source=r.get('source','army');ident=r['type_id']
            item=next((i for i in raw['items'] if i['type_id']==ident and i['source']==source),None)
            maximum=min(100,budget,int(item['remaining'])) if kind in ('troop','spell') and item else 1
            if maximum<1:continue
            rep=raw['typed_entities']['operations'][index]
            fields=[token('source',source),token('resource',ident,rep)]
            args=dict(data=ident,source=source,resource_key=f'{kind}:{source}:{ident}')
            if kind=='siege':args['slot']=r.get('slot',0)
            actions.append(leaf(op,fields,maximum=maximum,quantity=kind in ('troop','spell'),spatial=r['spatial'],position_mask=r.get('position_mask'),**args))
        if budget:
            modes={x['id']:x['cnt'] for x in native.get('hero_modes',[])}
            deployed={c.get('data') for c in getattr(env,'command_log',[]) if c.get('result')==0 and c.get('kind')=='hero'}
            from original_data_catalog import record,level_value
            for item in raw['items']:
                ident=item['type_id']
                if item['kind']!='hero' or item['remaining']<1 or ident in deployed or level_value(record('heroes',ident),0,'HasAltMode','FALSE')!='TRUE':continue
                mode=1-modes.get(ident,0)
                rep=node(ident,'resource',attributes=[attr('hero_mode',modes.get(ident,0),branch='configuration')],children=[public_definition(ident,item['level'])])
                actions.append(leaf('set_hero_mode',[token('hero',ident,rep),token('mode',mode)],data=ident,mode=mode))
        deployment=np.asarray(native['deployment_mask_half'],dtype=bool).reshape(100,100)
        for g in native.get('recalled_groups',[]):
            members=[]
            for u in g['units']:
                from .runtime_observation import runtime_attributes,runtime_children
                members.append(node(u['data'],'unit',attributes=[attr('level',u['level']),attr('hp',u.get('hp_raw'),status=u.get('hp_status')),attr('max_hp',u.get('max_hp_raw'),status=u.get('hp_status'))]+[attr(k,u[k]) for k in ('ability_ready','ability_used','ability_may_become_ready') if k in u]+runtime_attributes(u),children=[public_definition(u['data'],u['level'])]+runtime_children(u)))
            rep=node(kind='resource',attributes=[attr('source',category='source:'+g['source']),attr('remaining_count',len(members))],children=members)
            # Groups are controllable hand resources as well as choice candidates.
            typed['resources']=list(typed['resources'])+[rep]
            if budget and deployment.any():
                actions.append(leaf('redeploy_recalled',[token('source',g['source']),token('group',g['index'],rep)],spatial=True,position_mask=deployment,
                                    source=g['source'],group_index=g['index'],resource_key=f"recall:{g['source']}:{g['index']}"))
        remaining=env.initial_scenario.get('max_steps',16000)-env.frame['step']
        if remaining<1:raise RuntimeError('Original battle exceeded termination budget')
        unit=getattr(self,'tick_unit',1)
        if unit==1:actions.append(leaf('wait',maximum=min(self.maximum_wait,remaining),quantity=True))
        else:
            durations=[unit*2**i for i in range(32) if unit*2**i<=min(self.maximum_wait,max(unit,remaining))]
            actions.append(leaf('wait',maximum=len(durations),quantity=True,wait_durations=durations))
        return dict(protocol=PROTOCOL,phase='battle',revision=self.revision,typed_entities=typed,legal_actions=actions,
                    command_budget=budget,pending=[],configuration=self.plan,
                    context=dict(clock=native['step'],remaining_seconds=native['battle_remaining_seconds'],
                                 native_limiter=native['command_limiter'],preparation=native['battle_remaining_seconds']>180))

    def apply(self,observation,action):
        if observation['revision']!=self.revision or observation['context']['clock']!=self.env.env.integer(self.env.env.level+0x60) or self.env.frame['ended']:raise ValueError('Stale battle action')
        x=resolve(observation,action);op=x['choices'][0]['value']
        before=self.env.frame['step']
        if op=='wait':
            durations=x['execution'].get('wait_durations')
            remaining=durations[action['quantity']-1] if durations else action['quantity']
            remaining=min(remaining,self.env.initial_scenario.get('max_steps',16000)-before) if durations else remaining
            all_results=[]
            while remaining and not self.env.frame['ended']:
                start=self.env.frame['step'];batch=self.env.advance(min(240,remaining),[],endpoint_only=True)
                all_results.extend(batch['commands']);remaining-=self.env.frame['step']-start
            result=dict(ticks=self.env.frame['step']-before,commands=all_results,submitted=0,terminated=self.env.frame['ended'])
        else:
            commands=clean_execution(command(observation,action))
            unit=getattr(self,'tick_unit',1)
            batch=self.env.advance(unit,commands,endpoint_only=True)
            result=dict(ticks=self.env.frame['step']-before,commands=batch['commands'],submitted=len(commands),terminated=self.env.frame['ended'])
            if result['ticks']!=unit and not (result['terminated'] and 0<result['ticks']<=unit):raise RuntimeError('Battle action must advance one decision tick unit')
            if len(result['commands'])!=len(commands):raise RuntimeError(f"Native execution mismatch: submitted {len(commands)}, executed {len(result['commands'])}")
            bad=[r for r in result['commands'] if r['result']!=0]
            if bad:raise RuntimeError(f'Original engine rejected structured action: {bad}')
        self.observer.record(result['commands']);self.revision+=1
        return result
