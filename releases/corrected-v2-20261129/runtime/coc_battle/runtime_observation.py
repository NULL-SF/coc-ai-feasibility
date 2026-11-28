"""Native runtime fields -> typed entity attributes and nested effect sets."""
from .entity_schema import attr

RUNTIME_FIELDS=('runtime_present','lifetime_remaining_ticks','effect_remaining_ms','effect_age_ticks',
                'trap_triggered','trap_spent')
EFFECT_FIELDS=('level','effect_active','effect_activation_count','effect_cooldown_remaining_ms',
               'effect_activation_pending','effect_deactivation_pending','effect_time_since_activation_ms',
               'effect_duration_remaining_ms','effect_activation_delay_ms','effect_deactivation_delay_ms',
               'health_reduction_value','effect_remaining_ticks','effect_activation_delay_ticks')

def runtime_attributes(row):
    return [attr(k,row[k]) for k in RUNTIME_FIELDS if k in row]

def runtime_children(row):
    from .entity_observation import node,public_definition
    result=[]
    for effect in row.get('runtime_effects',[]):
        data=effect['type_id'];values=effect['attributes']
        if set(values)-set(EFFECT_FIELDS):raise ValueError('Unregistered runtime effect fields')
        children=[public_definition(data,values.get('level'))] if data else []
        result.append(node(data,'effect',attributes=[attr(k,v) for k,v in values.items()],children=children))
    return result
