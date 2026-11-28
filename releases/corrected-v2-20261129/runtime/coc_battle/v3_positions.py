"""Tile50 + native512 coordinates with exact original half-tile legality."""
import numpy as np

ENCODING='tile50-offset512-v1'
LEGACY='half100-offset256-v1'


def half_mask(mask):
    result=np.asarray(mask,dtype=bool)
    if result.shape!=(100,100):raise ValueError('Native half-tile mask must be 100x100')
    return result


def tile_mask(mask):
    return half_mask(mask).reshape(50,2,50,2).any(axis=(1,3))


def offset_masks(mask,cell,dx=None):
    if type(cell) is not int or not 0<=cell<2500:raise ValueError('Invalid tile cell')
    y,x=divmod(cell,50);quadrants=half_mask(mask)[2*y:2*y+2,2*x:2*x+2]
    if dx is None:return np.repeat(quadrants.any(axis=0),256)
    if type(dx) is not int or not 0<=dx<512:raise ValueError('Invalid x offset')
    return np.repeat(quadrants[:,dx//256],256)


def raw_coordinates(position,encoding=LEGACY):
    cell=position.get('cell');dx=position.get('offset_x');dy=position.get('offset_y')
    if encoding==ENCODING:size,pitch=50,512
    elif encoding==LEGACY:size,pitch=100,256
    else:raise ValueError('Unknown position encoding')
    if type(cell) is not int or not 0<=cell<size*size:raise ValueError('Invalid position cell')
    if any(type(v) is not int or not 0<=v<pitch for v in (dx,dy)):raise ValueError('Invalid native coordinate offset')
    y,x=divmod(cell,size);return x*pitch+dx,y*pitch+dy


def legal(mask,position,encoding=LEGACY):
    x,y=raw_coordinates(position,encoding)
    return bool(half_mask(mask)[y//256,x//256])
