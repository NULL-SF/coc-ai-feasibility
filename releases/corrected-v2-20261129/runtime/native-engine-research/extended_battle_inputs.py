"""Original avatar JSON loader and direct-attack input setup.

Evidence: d6e410 parses avatar JSON, d6ee7a alliance_units, d6f01a
hero_states, d6f897 town_hall_lvl; d52220 sets original commodities.
No combat object fields or battle rules are supplied by this adapter.
"""
import json
from engine_runtime import OUT


def make_home(r, layout):
    home = r.alloc(0x78)
    r.call(0xf90ed0, home)
    r.call(0xf91050, home, r.string(json.dumps(layout, separators=(',', ':'))))
    r.call(0xf910b0, home, r.parse_json(json.loads((OUT / 'decoded-assets/globals.json').read_text())))
    for offset in (0x38, 0x50):
        r.call(0x1066a30, home + offset, r.string('{"events":[]}'))
    return home


def make_avatar(r, configuration=None):
    avatar = r.alloc(0x488)
    r.call(0xd65690, avatar)
    if configuration:
        r.call(0xd6e410, avatar, r.parse_json(configuration))
    return avatar


def fill_inventory(r, avatar, items):
    inventory = []
    for item in items:
        category = item['data'] // 1000000 - 1
        data = r.call(0xe875b0, item['data'], category, category)
        if not data:
            raise ValueError(f'Original data unavailable: {item["data"]}')
        hero = category == 27
        if not hero:
            r.call(0xd52220, avatar, 0, data, item['count'])
        r.call(0xd52220, avatar, 1, data, item['level'] - 1)
        count = r.call(0xd521b0, avatar, data)
        level = r.call(0xd53db0, avatar, data)
        if (not hero and count != item['count']) or level != item['level'] - 1:
            raise ValueError(f'Original inventory mismatch: {item}, count={count}, level={level}')
        inventory.append(dict(item, pointer=data, name=r.string_value(data + 8).decode()))
    return inventory
