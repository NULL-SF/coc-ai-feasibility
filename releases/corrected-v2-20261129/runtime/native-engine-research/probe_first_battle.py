"""Load a tiny custom defender and army using the original game entry points.

Inputs are scenario configuration, not replacement combat rules. A successful
load/tick is reported separately from a completed attack.
"""
import json
import struct

from engine_runtime import EngineRuntime, OUT


SCENARIO = {
    'buildings': [
        {'id': 500000000, 'data': 1000001, 'lvl': 1, 'x': 20, 'y': 20},
        {'id': 500000001, 'data': 1000008, 'lvl': 0, 'x': 25, 'y': 20},
    ],
    'obstacles': [], 'traps': [], 'decos': [], 'units': [],
}


def main():
    runtime = EngineRuntime()
    state = runtime.restore(OUT / 'battle-initialization-checkpoint')
    report = {'scenario': SCENARIO, 'stage': 'restored', 'completed_battle': False}
    try:
        if not state.get('references_finalized'):
            raise RuntimeError('Original data reference passes have not completed')
        home = runtime.alloc(0x78)
        runtime.call(0xf90ed0, home)
        runtime.call(0xf91050, home, runtime.string(json.dumps(SCENARIO, separators=(',', ':'))))
        configuration = json.loads((OUT / 'decoded-assets/globals.json').read_text())
        runtime.call(0xf910b0, home, runtime.parse_json(configuration))
        # Explicit offline scenario with no calendar events or temporary buffs.
        for offset in (0x38, 0x50):
            runtime.call(0x1066a30, home + offset, runtime.string('{"events":[]}'))
        report['stage'] = 'home_constructed'
        defender = runtime.alloc(0x268)
        runtime.call(0xd79c30, defender)
        npc_data = runtime.call(0xe875b0, 17000002, 16, 16)
        if not npc_data or runtime.string_value(npc_data + 8) != b'NPC1':
            raise RuntimeError('NPC1 data lookup did not match the bundled table')
        runtime.call(0xd79da0, defender, npc_data, 0)
        attacker = runtime.alloc(0x488)
        runtime.call(0xd65690, attacker)
        barbarian = runtime.call(0xe875b0, 4000000, 3, 0x4b)
        if not barbarian:
            raise RuntimeError('Barbarian data lookup returned null')
        runtime.call(0xd52220, attacker, 0, barbarian, 20)
        report['army_count_before_load'] = runtime.call(0xd521b0, attacker, barbarian)
        if report['army_count_before_load'] != 20:
            raise RuntimeError('Original army-count getter did not confirm input')
        report['stage'] = 'avatars_constructed'
        mode = runtime.alloc(0x98)
        runtime.call(0x102da60, mode)
        runtime.call(0x1031230, mode, home, defender, attacker, 0, 0,
                     instructions=1_000_000_000, seconds=40)
        report['stage'] = 'npc_battle_loaded'
        level = runtime.read64(mode + 0x10)
        report['mode_state'] = struct.unpack('<I', runtime.uc.mem_read(mode, 4))[0]
        report['world_bounds'] = list(struct.unpack('<II', runtime.uc.mem_read(level + 0x18, 8)))
        report['level_fields'] = {hex(i): hex(runtime.read64(level+i)) for i in range(0,0xa0,8)}
        report['time_before'] = bytes(runtime.uc.mem_read(level + 0x60, 16)).hex()
        runtime.call(0x102eb00, mode)
        report['time_after'] = bytes(runtime.uc.mem_read(level + 0x60, 16)).hex()
        report['stage'] = 'first_tick_returned'
        runtime.save(OUT / 'first-battle-checkpoint', dict(state, mode=mode,
                     home=home, defender=defender, attacker=attacker, barbarian=barbarian))
    except Exception as exc:
        report['error'] = str(exc)
        from unicorn.x86_const import UC_X86_REG_RIP
        report['error_pc'] = hex(runtime.uc.reg_read(UC_X86_REG_RIP))
    report['events'] = runtime.events[-12:]
    (OUT / 'first-battle-probe.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
