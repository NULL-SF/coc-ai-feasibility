"""Cursor-based lossless per-tick observations for local AI consumers.

Example: client=OriginalBattleClient(); frames=client.pull()
Continue calling pull(): slower consumers catch up without skipping steps.
A battle reset raises an error instead of mixing two episodes.
"""
import json
import struct
import urllib.request
from urllib.parse import urlencode


class OriginalBattleClient:
    def __init__(self, base_url='http://127.0.0.1:8766'):
        self.base_url = base_url.rstrip('/')
        self.after = -1
        self.schema = self._schema()
        self.battle_id = self.schema['battle_id']
        self.latest_step = -1

    def _schema(self):
        with urllib.request.urlopen(self.base_url+'/api/observation-schema', timeout=30) as response:
            result = json.load(response)
        if result['format'] != 'coc-observations-v1':
            raise ValueError('Unsupported observation format')
        return result

    def pull(self, limit=120):
        query = urlencode({'after': self.after, 'limit': limit, 'battle_id': self.battle_id})
        with urllib.request.urlopen(self.base_url+'/api/observations.bin?'+query, timeout=30) as response:
            if response.headers['X-Coc-battle-id'] != self.battle_id:
                raise RuntimeError('Battle changed; create a new observation client')
            next_after = int(response.headers['X-Coc-next-after'])
            self.latest_step = int(response.headers['X-Coc-latest-step'])
            buffer = memoryview(response.read())
        offset = 0
        frames = []
        names = self.schema['data_names']
        while offset < len(buffer):
            magic, step, clock, checksum, destruction, ended, count, inv_count = struct.unpack_from('<8I', buffer, offset)
            if magic != 0x31434f43 or step != self.after+len(frames)+1 or count > 12000 or inv_count > 1000:
                raise ValueError('Invalid or discontinuous observation stream')
            offset += 32
            inventory = []
            for _ in range(inv_count):
                data, number, level = struct.unpack_from('<3I', buffer, offset)
                inventory.append({'data': data, 'count': number, 'level': level})
                offset += 12
            entities = []
            for _ in range(count):
                _, entity_id, kind, village, data, x, y, hp, max_hp, hp_active, hp_present = struct.unpack_from('<Q10i', buffer, offset)
                offset += 48
                if str(data) not in names:
                    self.schema = self._schema()
                    if self.schema['battle_id'] != self.battle_id:
                        raise RuntimeError('Battle changed while resolving original data names')
                    names = self.schema['data_names']
                entity = {'id': entity_id, 'kind': kind, 'village': village, 'data': data,
                          'name': names[str(data)], 'x_raw': x, 'y_raw': y}
                if hp_present:
                    entity.update(hp_raw=hp, max_hp_raw=max_hp, hp_component_active=bool(hp_active))
                entities.append(entity)
            frames.append({'step': step, 'clock': clock, 'native_checksum': checksum,
                           'destruction': destruction, 'ended': bool(ended),
                           'entities': entities, 'inventory': inventory})
        if offset != len(buffer) or (frames[-1]['step'] if frames else self.after) != next_after:
            raise ValueError('Truncated observation stream or inconsistent cursor')
        self.after = next_after
        return frames
