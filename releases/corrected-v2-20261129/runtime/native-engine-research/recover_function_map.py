"""Recover unwind-index function starts and native registration candidates.

All addresses are module-relative offsets in the emulated DT_INIT snapshot.
The next unwind entry is only an upper bound, not a verified function end.
"""
import bisect
import json
import pathlib
import struct

from capstone import Cs, CS_ARCH_X86, CS_MODE_64

OUT = pathlib.Path(__file__).resolve().parent / 'international-18.647.5'
BASE = 0x10000000


def main():
    data = (OUT / 'libg-init-memory.bin').read_bytes()
    hdr = 0x353508
    assert data[hdr:hdr + 4] == bytes.fromhex('011b033b')
    count = struct.unpack_from('<I', data, hdr + 8)[0]
    starts = [hdr + struct.unpack_from('<i', data, hdr + 12 + i * 8)[0]
              for i in range(count)]
    assert starts == sorted(starts)
    refs = json.loads((OUT / 'recovered-anchor-references.json').read_text())
    groups = {}
    for ref in refs['rip_relative_references']:
        offset = int(ref['module_offset'], 16)
        index = bisect.bisect_right(starts, offset) - 1
        if index < 0:
            continue
        start = starts[index]
        group = groups.setdefault(start, {'unwind_start': hex(start),
            'next_unwind_start_upper_bound': hex(starts[index + 1]), 'references': []})
        group['references'].append(ref)

    def string_at(pointer):
        offset = pointer - BASE
        if not 0 <= offset < len(data):
            return None
        end = data.find(b'\0', offset, offset + 512)
        if end < 0:
            return None
        try:
            return data[offset:end].decode('ascii')
        except UnicodeDecodeError:
            return None

    natives = []
    # The createGameMain anchor supplies alignment for its surrounding JNI table.
    center = 0x18839d0
    for pos in range(center - 24 * 128, center + 24 * 128, 24):
        nameptr, sigptr, fnptr = struct.unpack_from('<QQQ', data, pos)
        name, signature = string_at(nameptr), string_at(sigptr)
        fn = fnptr - BASE
        if (name and name.replace('_', '').isalnum() and signature and
                signature.startswith('(') and ')' in signature and 0 <= fn < len(data)):
            natives.append({'table_offset': hex(pos), 'name': name,
                'signature': signature, 'function_offset': hex(fn),
                'has_unwind_start': fn in starts})
    report = {'unwind_entries': count,
              'method': 'PT_GNU_EH_FRAME binary-search table, data-relative sdata4 entries',
              'limitations': 'Function starts come from unwind metadata; next entry is only an upper bound. Native entries are structural candidates, not executed registrations.',
              'anchored_functions': list(groups.values()), 'native_method_candidates': natives}
    (OUT / 'recovered-function-map.json').write_text(json.dumps(report, indent=2))
    cs = Cs(CS_ARCH_X86, CS_MODE_64)
    selected = [g for g in groups.values() if any('createCommand' in r['text'] or
                'decodeCommand' in r['text'] for r in g['references'])]
    dump = []
    for group in selected:
        start = int(group['unwind_start'], 16)
        end = min(int(group['next_unwind_start_upper_bound'], 16), start + 16384)
        dump.append(json.dumps(group, indent=2))
        dump.extend(f'{ins.address:08x}: {ins.mnemonic} {ins.op_str}'
                    for ins in cs.disasm(data[start:end], start))
    (OUT / 'command-functions.disassembly.txt').write_text('\n'.join(dump) + '\n')
    print(json.dumps({'unwind_entries': count, 'anchored_functions': len(groups),
          'native_method_candidates': natives, 'command_functions': selected}, indent=2))


if __name__ == '__main__':
    main()
