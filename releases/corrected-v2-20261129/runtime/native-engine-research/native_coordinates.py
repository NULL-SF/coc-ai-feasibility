"""World-coordinate ABI shared by native command adapters.

One original tile is 512 integer units. Do not scale by viewport pixels,
layout-export padding, model grid size, or townhall level.
"""
import math
RAW_PER_TILE=512
MAP_TILES=50  # Main-village LogicLevel raw bounds 25600, verified against the pinned APK.

def world_to_raw(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError('Expected a finite world coordinate')
    # Match the existing native JavaScript command transport, including ties.
    return math.floor(value*RAW_PER_TILE+.5)

def raw_to_world(value):
    if isinstance(value,bool) or not isinstance(value,int):raise ValueError('Expected an integer native coordinate')
    return value/RAW_PER_TILE
