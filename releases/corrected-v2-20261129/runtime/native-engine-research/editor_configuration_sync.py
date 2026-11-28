"""Host configuration handoff; original native Save/Cancel stay authoritative."""
from copy import deepcopy


def comparable(scenario):
    value=deepcopy(scenario)
    # Scheduled demonstrations are not the next attack's configuration.
    value.pop('actions',None)
    for obj in value['layout'].get('buildings',[]):
        # Native resource-production timestamp is not a defense configuration.
        obj.pop('res_time',None)
    for obj in value['layout'].get('heroFlags',[]):
        for key in list(obj):
            if key.startswith('m_defendingHeroDraft_'):obj.pop(key)
    return value


def merged_layout(source,baseline,latest):
    """Apply only native committed changes, not serializer-added defaults."""
    if comparable({'layout':baseline})==comparable({'layout':latest}):
        return deepcopy(source)
    result=deepcopy(source if source.get('exp_ver')==latest.get('exp_ver') else baseline)
    for group in ('buildings','traps','heroFlags','obstacles','decos'):
        old={o['id']:o for o in baseline.get(group,[])}
        original={o['id']:o for o in result.get(group,[])}
        merged=[]
        for obj in latest.get(group,[]):
            before=old.get(obj['id'],{})
            target=deepcopy(original.get(obj['id'],obj))
            for key in before.keys()|obj.keys():
                if key=='res_time' or key.startswith('m_defendingHeroDraft_'):continue
                if before.get(key)==obj.get(key):continue
                if key in obj:target[key]=deepcopy(obj[key])
                else:target.pop(key,None)
            merged.append(target)
        result[group]=merged
    for key in latest.keys()|baseline.keys():
        if key in ('buildings','traps','heroFlags','obstacles','decos'):continue
        if latest.get(key)!=baseline.get(key):
            if key in latest:result[key]=deepcopy(latest[key])
            else:result.pop(key,None)
    return result


def save_configuration(editor,configurations,expected_session):
    """Persist the native commit without replacing an active combat episode.

    The caller holds configurations.lock, the same lock order as editor/create.
    Cancel exports the previous native commit and is therefore a storage no-op.
    """
    with editor.lock:
        desired=editor.export(expected_session)['scenario']
        desired['layout']=merged_layout(editor.scene.env.scenario['layout'],editor.sync_layout_baseline,desired['layout'])
        # Validate the actual merged configuration that will enter the engine.
        from extended_scenario import validate_scenario
        from defense_configuration import inspect
        desired=validate_scenario(desired)
        issues=inspect(desired)['issues']
        if issues:raise ValueError('; '.join(i['message'] for i in issues))
        previous=configurations.read()
        saved=configurations.save(desired,previous['revision'])
        return {'saved':True,'changed':saved['revision']!=previous['revision'],
                'revision':saved['revision'],'editor_session':editor.scene.battle_id}


def synchronize(editor,battle,expected_session):
    """Compatibility for the running pre-migration server until its next restart."""
    with editor.lock:
        desired=editor.export(expected_session)['scenario']
        desired['layout']=merged_layout(editor.scene.env.scenario['layout'],editor.sync_layout_baseline,desired['layout'])
        from extended_scenario import validate_scenario
        from defense_configuration import inspect
        desired=validate_scenario(desired)
        issues=inspect(desired)['issues']
        if issues:raise ValueError('; '.join(i['message'] for i in issues))
        with battle.lock:
            current=battle.env.scenario if battle.env else None
            if current is not None and comparable(current)==comparable(desired):
                editor.source_battle_id=battle.battle_id
                return {'applied':False,'battle_id':battle.battle_id,'editor_session':editor.scene.battle_id}
            if battle.battle_id!=editor.source_battle_id:
                raise ValueError('当前战场已被其他页面更改，未覆盖新配置。请保留/导出已保存阵型，再从当前战场重新进入布阵。')
            result=battle.create(desired)
            if result.get('error'):raise RuntimeError(result['error'])
            editor.source_battle_id=battle.battle_id
            return {'applied':True,'battle_id':battle.battle_id,'editor_session':editor.scene.battle_id}
