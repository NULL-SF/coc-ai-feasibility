"""Environment-only hidden garrison sampling from explicit legal candidates."""
from copy import deepcopy
import math
import random

from ._legacy import NATIVE
from .profiles import object_fields, rows
from input_validation import integer
from level_configuration import configuration_choices, native_donations, sync_castle
from extended_scenario import validate_scenario


def sample_defender_reinforcements(scenario, candidates, *, seed=None):
    """Return a new scenario with one weighted garrison; never alter draft input.

    Candidate units use one-based levels. Weights describe a training mixture,
    not known enemy probabilities. seed controls this sampler, not native RNG.
    All candidates are checked before drawing, so invalid choices do not cause
    intermittent failures or silently disappear from the requested mixture.
    """
    options = configuration_choices(scenario)
    prepared = []
    weights = []
    for candidate in rows(candidates, 'garrison candidates'):
        object_fields(candidate, ('weight', 'units'), 'garrison candidate')
        weight = candidate.get('weight', 1)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ValueError('Garrison weight must be finite and nonnegative')
        native = []
        for unit in rows(candidate['units'], 'garrison units'):
            object_fields(unit, ('type_id', 'level', 'count'), 'garrison unit')
            native.append({'id': integer(unit['type_id'], 0, 200000000),
                           'lvl': integer(unit['level'], 1, 1000)-1,
                           'cnt': integer(unit['count'], 1, 1000)})
        native = native_donations(native, options['defender_reinforcements'], defender=True)
        value = deepcopy(scenario)
        value.setdefault('defender', {})['alliance_units'] = native
        sync_castle(value, 'defender', options['defender_capacities'])
        prepared.append(validate_scenario(value))
        weights.append(weight)
    if not prepared or not sum(weights):
        raise ValueError('At least one positive-weight garrison candidate is required')
    if not math.isfinite(sum(weights)):
        raise ValueError('Garrison weight sum must be finite')
    return random.Random(seed).choices(prepared, weights=weights, k=1)[0]
