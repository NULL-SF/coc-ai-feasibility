"""Lossless binary Frida transport for the existing per-tick observation schema.

This decodes snapshots, not combat rules. Native data names are resolved once
from their actual pinned data records. No frames or entity fields are dropped.
"""
import struct

HEADER = struct.Struct('<8I')
ENTITY = struct.Struct('<Q10i')
INVENTORY = struct.Struct('<3I')
MAGIC = 0x31434F43


class PackedObservations:
    def __init__(self, rpc):
        self.rpc = rpc
        self.names = {}
        self.data_names = {}
        self.last_packets = []

    def decode(self, payload, start, expected_count):
        buffer = memoryview(payload)
        offset = 0
        frames = []
        missing = set()
        unresolved = []
        data_pointers = {}
        packets = []
        while offset < len(buffer):
            packet_start = offset
            if len(buffer) - offset < HEADER.size:
                raise ValueError('Truncated native snapshot header')
            magic, step, clock, checksum, destruction, ended, count, inventory_count = HEADER.unpack_from(buffer, offset)
            if magic != MAGIC or count > 12000 or inventory_count > 1000 or ended not in (0, 1):
                raise ValueError('Invalid native snapshot header')
            if step != start + len(frames) + 1 or len(frames) >= expected_count:
                raise ValueError('Missing, duplicate or out-of-order native snapshot')
            offset += HEADER.size
            end = offset + inventory_count * INVENTORY.size + count * ENTITY.size
            if end > len(buffer):
                raise ValueError('Truncated native snapshot payload')
            inventory = [dict(zip(('data', 'count', 'level'), row)) for row in
                         INVENTORY.iter_unpack(buffer[offset:offset + inventory_count * INVENTORY.size])]
            offset += inventory_count * INVENTORY.size
            entities = []
            for pointer, entity_id, kind, village, data, x, y, hp, max_hp, hp_active, hp_present in ENTITY.iter_unpack(buffer[offset:end]):
                entity = {'id': entity_id, 'kind': kind, 'village': village, 'data': data,
                          'name': self.names.get(pointer, pointer), 'x_raw': x, 'y_raw': y}
                if pointer not in self.names:
                    missing.add(pointer)
                    unresolved.append((entity, pointer))
                data_pointers[data] = pointer
                if hp_present:
                    entity.update(hp_raw=hp, max_hp_raw=max_hp, hp_component_active=bool(hp_active))
                entities.append(entity)
            offset = end
            packets.append(bytes(buffer[packet_start:end]))
            frames.append({'step': step, 'clock': clock, 'native_checksum': checksum,
                           'destruction': destruction, 'ended': bool(ended),
                           'entities': entities, 'inventory': inventory})
        if not frames or (len(frames) != expected_count and not frames[-1]['ended']):
            raise ValueError('Native snapshot batch lost ticks')
        if missing:
            pointers = sorted(missing)
            names = self.rpc.names([hex(p) for p in pointers])
            if len(names) != len(pointers):
                raise ValueError('Native data name count mismatch')
            self.names.update(zip(pointers, names))
        # Cached names are assigned during decoding. Only newly encountered
        # pointers need a second visit; resolve data names once per distinct ID,
        # preserving the last occurrence even if a batch uses multiple pointers.
        for entity, pointer in unresolved:
            entity['name'] = self.names[pointer]
        self.data_names.update((data, self.names[pointer]) for data, pointer in data_pointers.items())
        self.last_packets = packets
        return frames
