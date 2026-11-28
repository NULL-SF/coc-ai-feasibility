"""Version-pinned original-code battle adapter. No replacement combat rules."""
import hashlib
import json
import struct

from unicorn import UC_HOOK_CODE
from unicorn.x86_const import UC_X86_REG_RAX, UC_X86_REG_R13
from engine_runtime import EngineRuntime, OUT, BASE
from probe_first_battle import SCENARIO


class BattleEnvironment:
    def __init__(self, scenario):
        self.scenario = scenario
        self.runtime = r = EngineRuntime()
        state = r.restore(OUT / 'battle-initialization-checkpoint')
        if not state.get('references_finalized'):
            raise RuntimeError('Incomplete resource initialization')
        self._create_battle()
        r.uc.hook_add(UC_HOOK_CODE, self._command_result,
                      begin=BASE + 0xe06d9e, end=BASE + 0xe06d9e)

    @classmethod
    def from_initialized_runtime(cls, scenario, runtime):
        instance = cls.__new__(cls)
        instance.scenario = scenario
        instance.runtime = runtime
        instance._create_battle()
        return instance

    def _create_battle(self):
        r = self.runtime
        scenario = self.scenario
        self.home = r.alloc(0x78)
        r.call(0xf90ed0, self.home)
        layout = scenario.get('layout', SCENARIO)
        r.call(0xf91050, self.home, r.string(json.dumps(layout, separators=(',', ':'))))
        configuration = json.loads((OUT / 'decoded-assets/globals.json').read_text())
        r.call(0xf910b0, self.home, r.parse_json(configuration))
        for offset in (0x38, 0x50):
            r.call(0x1066a30, self.home + offset, r.string('{"events":[]}'))
        self.attacker = r.alloc(0x488)
        r.call(0xd65690, self.attacker)
        self.inventory = []
        for item in scenario['army'] + scenario.get('spells', []):
            category, fallback = (25, 0x4c) if item['data'] >= 26000000 else (3, 0x4b)
            data = r.call(0xe875b0, item['data'], category, fallback)
            if not data:
                raise ValueError(f'Unknown data {item["data"]}')
            r.call(0xd52220, self.attacker, 0, data, item['count'])
            # Native commodity enum 1 is upgrade level (zero-based), not 6.
            r.call(0xd52220, self.attacker, 1, data, item['level'] - 1)
            count = r.call(0xd521b0, self.attacker, data)
            level = r.call(0xd53db0, self.attacker, data)
            if count != item['count'] or level != item['level'] - 1:
                raise ValueError(('Native inventory mismatch', item, count, level))
            self.inventory.append(dict(item, name=r.string_value(data + 8).decode(), pointer=data))
        self.mode = r.alloc(0x98)
        r.call(0x102da60, self.mode)
        self.defender = r.alloc(0x488)
        r.call(0xd65690, self.defender)
        from original_battle_mode import load_original_attack
        self.mode_info = load_original_attack(r, self.mode, self.home, self.defender,
            self.attacker, scenario, instructions=1_000_000_000, seconds=40)
        self.level = r.read64(self.mode + 16)
        self.step_index = 0
        self.commands = []
        self.queued = []
        self.names = {}

    def integer(self, pointer):
        return struct.unpack('<i', self.runtime.uc.mem_read(pointer, 4))[0]

    def _command_result(self, uc, address, size, user_data):
        result = uc.reg_read(UC_X86_REG_RAX) & 0xffffffff
        command = uc.reg_read(UC_X86_REG_R13)
        item = next((x for x in reversed(self.queued) if x['pointer'] == command), {})
        self.commands.append({k: v for k, v in dict(item, result=result if result < 2**31 else result - 2**32,
                              clock=self.integer(self.level + 0x60)).items() if k != 'pointer'})

    def queue(self, action):
        r = self.runtime
        is_spell = action['kind'] == 'spell'
        command_type, loader = (7739, 0xdfc7e0) if is_spell else (7885, 0xe124b0)
        slot = r.alloc(8)
        r.call(0xe02c60, slot, command_type)
        command = r.read64(slot)
        value = {'base': {'t': self.integer(self.level + 0x60)}, 'd': action['data'],
                 'x': round(action['x'] * 512), 'y': round(action['y'] * 512)}
        if not is_spell:
            value.update(a=False, s=0)
        r.call(loader, command, r.parse_json(value))
        self.queued.append(dict(action, pointer=command, command_type=command_type))
        r.call(0xe06550, r.read64(self.mode + 24), slot)

    def step(self):
        ended = bool(self.runtime.call(0x102eb00, self.mode))
        self.step_index += 1
        return ended

    def observe(self):
        r = self.runtime
        entities = []
        for village in range(2):
            manager = r.read64(self.level + 0x68 + village * 8)
            if not manager:
                continue
            for kind in range(11):
                array = r.read64(manager + kind * 8)
                if not array:
                    continue
                count = self.integer(array + 12)
                if not 0 <= count <= 10000:
                    raise ValueError('Invalid native object array size')
                pointers = r.read64(array)
                for index in range(count):
                    obj = r.read64(pointers + index * 8)
                    if not obj:
                        continue
                    data = r.read64(obj + 24)
                    data_id = self.integer(data + 24)
                    if data_id not in self.names:
                        self.names[data_id] = r.string_value(data + 8).decode()
                    entity = {'id': self.integer(obj + 0x30), 'kind': kind, 'village': village,
                              'data': data_id, 'name': self.names[data_id],
                              'x_raw': self.integer(obj + 0x20), 'y_raw': self.integer(obj + 0x24)}
                    # Original component type 2, original vtable type getter
                    # 0xf643c0 returns 2. Current/max HP fields are native fixed
                    # point values; preserve raw units rather than round them.
                    mask = self.integer(obj + 0x34)
                    hp = r.read64(obj + 0x38 + 2 * 8)
                    if hp and r.read64(hp) == getattr(r, 'base', BASE) + 0x1862e50:
                        entity.update(hp_raw=self.integer(hp + 0x20), max_hp_raw=self.integer(hp + 0x1c),
                                      hp_component_active=bool(mask & (1 << 2)))
                    entities.append(entity)
        log = r.read64(self.level + 0x40)
        return {'step': self.step_index, 'clock': self.integer(self.level + 0x60),
                'native_checksum': r.call(0x1031c60, self.mode, 0, 1, 1) & 0xffffffff,
                'destruction': self.integer(log + 0x1d0),
                'ended': bool(r.uc.mem_read(log + 0x1ba, 1)[0]),
                'entities': entities,
                'inventory': [{'data': x['data'], 'count': r.call(0xd521b0, self.attacker, x['pointer']),
                               'level': r.call(0xd53db0, self.attacker, x['pointer']) + 1}
                              for x in self.inventory]}

    @staticmethod
    def digest(frame):
        return hashlib.sha256(json.dumps(frame, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
