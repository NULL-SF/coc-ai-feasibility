"""Isolated original avatar/command decoding probe. Not a siege battle validation."""
import json
import struct
from engine_runtime import ROOT, OUT
from extended_battle_inputs import make_avatar
from serve_original_battle import Battle
from probe_first_battle import SCENARIO


def main():
    battle = Battle()
    result = {'official_client_reference': False, 'scope': 'Original avatar selector and command JSON decoding only; no siege deployment claimed'}
    try:
        scenario = json.loads((OUT / 'matrix/manifest.json').read_text())['cases'][0]
        scenario['layout'] = SCENARIO
        battle.create(scenario)
        r = battle.runtime
        avatar = make_avatar(r, {'town_hall_lvl': 11, 'alliance_id_low': 1,
                                'castle_lvl': 7, 'castle_total': 40, 'castle_used': 40,
                                'alliance_unit_visit_capacity': 40, 'alliance_unit_siege_visit_capacity': 2,
                                'castle_total_sm': 2, 'castle_used_sm': 2,
                                'alliance_units': [{'id': 4000051, 'cnt': 1, 'lvl': 0},
                                                   {'id': 4000052, 'cnt': 1, 'lvl': 0},
                                                   {'id': 4000000, 'cnt': 5, 'lvl': 0}]})
        result['original_inventory_prepare'] = '0xd58a20'
        r.call(0xd58a20, avatar)
        result['selector_rows'] = []
        for index in (-1, 0, 1, 2, 3):
            selected = r.call(0xd54ae0, avatar, index)
            row = {'index': index, 'found': bool(selected)}
            if selected:
                data = r.read64(selected)
                row.update(data=struct.unpack('<i', r.mem_read(data + 24, 4))[0],
                           name=r.string_value(data + 8).decode(),
                           count=struct.unpack('<i', r.mem_read(selected + 12, 4))[0])
            result['selector_rows'].append(row)
        slot = r.alloc(8)
        r.call(0xe02c60, slot, 7885)
        command = r.read64(slot)
        payload = {'base': {'t': 0}, 'd': 4000051, 'x': 512, 'y': 512, 'a': True, 's': 1}
        r.call(0xe124b0, command, r.parse_json(payload))
        result['command_decode'] = {'input': payload,
                                   'a': bool(r.mem_read(command + 0x20, 1)[0]),
                                   's': struct.unpack('<i', r.mem_read(command + 0x24, 4))[0]}
        result['error'] = None
    except Exception as exc:
        result['error'] = str(exc)
    finally:
        battle.stop()
        path = ROOT / 'android-runtime/original-special-deploy-probe.json'
        path.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
    if result.get('error'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
