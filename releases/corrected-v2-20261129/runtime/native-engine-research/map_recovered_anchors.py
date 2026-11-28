"""Locate verified RIP-relative string references in a derived memory image.

Offsets are relative to the emulated module base, not original ELF file offsets.
These references are anchors, not automatically identified function starts.
"""
import json
import pathlib
import re
import struct

from capstone import Cs, CS_ARCH_X86, CS_MODE_64

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / 'international-18.647.5'
BASE = 0x10000000


def main():
    data = (OUT / 'libg-init-memory.bin').read_bytes()
    terms = ('LogicGameMode', 'LogicLevel', 'LogicCommand', 'LogicBattleLog',
             'LogicDataTables', 'ResourceManager', 'createGameMain',
             'logic/characters.csv', 'logic/buildings.csv', 'logic/projectiles.csv')
    anchors = {m.start(): m.group().decode() for m in re.finditer(rb'[\x20-\x7e]{8,}', data)
               if any(t.encode() in m.group() for t in terms)}
    cs = Cs(CS_ARCH_X86, CS_MODE_64)
    references = []
    pattern = rb'[\x48\x4c]\x8d[\x05\x0d\x15\x1d\x25\x2d\x35\x3d].{4}'
    for match in re.finditer(pattern, data, re.DOTALL):
        pos = match.start()
        target = pos + 7 + struct.unpack_from('<i', data, pos + 3)[0]
        if target not in anchors:
            continue
        ins = next(cs.disasm(match.group(), pos), None)
        if ins is None or ins.size != 7 or ins.mnemonic != 'lea' or 'rip' not in ins.op_str:
            continue
        references.append({'module_offset': hex(pos), 'target_offset': hex(target),
                           'text': anchors[target], 'instruction': f'{ins.mnemonic} {ins.op_str}'})
    pointers = []
    for target, text in anchors.items():
        needle = struct.pack('<Q', BASE + target)
        pos = data.find(needle)
        while pos >= 0:
            entry = {'table_offset': hex(pos), 'target_offset': hex(target), 'text': text}
            if text == 'createGameMain' and pos + 24 <= len(data):
                signature, function = struct.unpack_from('<QQ', data, pos + 8)
                so = signature - BASE
                if 0 <= so < len(data):
                    end = data.find(b'\0', so, so + 512)
                    entry['candidate_signature'] = data[so:end].decode('ascii', 'replace') if end >= 0 else None
                entry['candidate_function_offset'] = hex(function - BASE)
            pointers.append(entry)
            pos = data.find(needle, pos + 1)
    report = {'image': 'libg-init-memory.bin', 'base': hex(BASE),
              'caveat': 'Partially initialized private memory snapshot; anchors are not verified battle API functions.',
              'anchors': [{'offset': hex(k), 'text': v} for k, v in anchors.items()],
              'rip_relative_references': references, 'absolute_pointer_references': pointers}
    (OUT / 'recovered-anchor-references.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'anchors': len(anchors), 'code_references': len(references),
                      'pointer_references': len(pointers), 'sample': references[:15],
                      'game_creation_table_candidates': [x for x in pointers if x['text'] == 'createGameMain']}, indent=2))


if __name__ == '__main__':
    main()
