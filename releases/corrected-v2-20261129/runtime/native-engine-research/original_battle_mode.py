"""18.647.5 native attack entry selection, without replacing mode rules.

War evidence: AllianceWarAttackAvatarMessage 0xc201fe..0xc20337 maps to
GameMode source 4/7/9; source 4 dispatches 0xbf5b39..0xbf5b79 to 0x1031730
with subtype 0. That complete loader chooses LogicLevel state 5 itself.
"""
import struct

MODES = ('direct', 'clan_war')


def load_original_attack(r, mode, home, defender, attacker, scenario, **limits):
    kind = scenario.get('battle_mode', 'direct')
    if kind not in MODES:
        raise ValueError('Unsupported battle_mode: ' + str(kind))
    if kind == 'clan_war':
        # Ordinary clan war, not friendly war (subtype 1) or arranged war (2).
        # Slot/config argument remains the same explicit offline config as direct.
        r.call(0x1031730, mode, home, defender, attacker, 0, 0, 0, 0, 0, **limits)
        entry, expected = 0x1031730, 5
        # Original READY_FOR_WAR_ATTACK_CHECK deliberately blocks deployment
        # until attack-data response is applied. The offline host supplies the
        # configured local battle, through the complete original response command
        # (constructor 0xc20052, execution 0xe32940), never a flag write.
        level = r.read64(mode + 0x10)
        ready = r.alloc(0x30)
        r.call(0xe32860, ready)
        result = r.call(0xe32940, ready, level) & 0xffffffff
        r.call(0xe32880, ready)
        r.call(0x17ce6d0, ready)
        if result != 0:
            raise RuntimeError(f'Original war attack-data command rejected: {result}')
    else:
        r.call(0x10305b0, mode, home, defender, attacker,
               0, 0, 0, 0, r.alloc(16), 0, 0, **limits)
        entry, expected = 0x10305b0, 1
    level = r.read64(mode + 0x10)
    actual = struct.unpack('<i', r.uc.mem_read(level + 0x260, 4))[0]
    if actual != expected:
        raise RuntimeError(f'Original mode readback {actual}, expected {expected}')
    return {'battle_mode': kind, 'entry': hex(entry), 'native_level_mode': actual,
            'offline_attack_data_command': {'type': 7080, 'execute': '0xe32940', 'result': 0,
                'timing': 'offline initialization before tick 0'} if kind == 'clan_war' else None,
            'official_client_equivalence_verified': False}
