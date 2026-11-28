"""Versioned training objectives using confirmed original battle-log damage.

The packed destruction field matches original result.native_damage on the
baseline/defeat/TH11 reference traces (100/0/62). Stars remain unknown and are
not reconstructed from damage. Full star-priority training is a later version.
"""
import math

VERSION = 'native-destruction-percent-v1'


def score(frame):
    damage = frame['destruction']
    if isinstance(damage, bool) or not isinstance(damage, (int, float)) or not math.isfinite(damage) or not 0 <= damage <= 100:
        raise ValueError('Invalid original destruction percentage')
    return damage/100.


def interval_reward(previous, current):
    return score(current)-score(previous)
