import struct
import unittest

import coc_battle  # Loads the pinned native transport module path.
from packed_battle_observations import PackedObservations


class Names:
    def __init__(self):
        self.calls = []

    def names(self, pointers):
        self.calls.append(pointers)
        return ['name-' + p for p in pointers]


def packet(step, entities):
    return struct.pack('<8I', 0x31434f43, step, step, 0, 0, 0, len(entities), 0) + b''.join(
        struct.pack('<Q10i', pointer, ident, 1, 0, data, 512, -512, 100, 200, 1, hp)
        for pointer, ident, data, hp in entities)


class PackedObservationTests(unittest.TestCase):
    def test_mixed_cached_new_names_duplicate_data_and_independent_entities(self):
        rpc = Names()
        decoder = PackedObservations(rpc)
        first = decoder.decode(packet(1, [(100, 1, 4000000, 1)]), 0, 1)
        raw = packet(2, [(100, 1, 4000000, 1), (200, 2, 4000000, 0)]) + packet(3, [(100, 3, 4000000, 1)])
        frames = decoder.decode(raw, 1, 2)
        self.assertEqual([e['name'] for f in frames for e in f['entities']], ['name-0x64', 'name-0xc8', 'name-0x64'])
        self.assertEqual(decoder.data_names[4000000], 'name-0x64')
        self.assertNotIn('hp_raw', frames[0]['entities'][1])
        self.assertEqual(frames[0]['entities'][0]['hp_raw'], 100)
        self.assertEqual(first[0]['entities'][0]['name'], 'name-0x64')
        self.assertEqual(len(rpc.calls), 2)
        self.assertEqual(decoder.last_packets, [packet(2, [(100, 1, 4000000, 1), (200, 2, 4000000, 0)]), packet(3, [(100, 3, 4000000, 1)])])
        decoder.decode(raw, 1, 2)
        self.assertEqual(len(rpc.calls), 2)

    def test_malformed_batches_still_rejected(self):
        decoder = PackedObservations(Names())
        raw = packet(1, [(100, 1, 4000000, 1)])
        for payload, start, count in [(raw[:-1], 0, 1), (raw, 1, 1), (raw, 0, 2)]:
            with self.assertRaises(ValueError):
                decoder.decode(payload, start, count)
