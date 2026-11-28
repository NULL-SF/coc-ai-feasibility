"""The original UnitSlot JSON stores super troop levels relative to its minimum.

107b190 calls e806f0 when loading; 107b050 calls e806b0 when saving.
The verified minimum from e80660 is exactly this reversible offset.
"""
from original_data_catalog import record, level_value
from defense_configuration import donation_limits


def donation_level_offset(ident):
    if ident//1000000 != 4:
        return 0
    meta=record('characters',ident)
    if level_value(meta,0,'EnabledBySuperLicence','FALSE')!='TRUE':
        return 0
    return donation_limits()[ident]['min_level0']


def donation_level(ident, native_level):
    return native_level + donation_level_offset(ident) + 1


def native_donation_level(ident, level):
    return level - 1 - donation_level_offset(ident)
