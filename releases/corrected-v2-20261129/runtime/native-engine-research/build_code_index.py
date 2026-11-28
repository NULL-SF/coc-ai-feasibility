"""Index direct calls and RIP-relative operands within unwind-start intervals.

Intervals are conservative bounds from the next unwind entry. This is a
navigation index; aliases, inlining and unindexed instructions remain possible.
"""
import bisect
import pathlib
import re
import sqlite3
import struct

from capstone import Cs, CS_ARCH_X86, CS_MODE_64

OUT = pathlib.Path(__file__).resolve().parent / 'international-18.647.5'


def main():
    data = (OUT / 'libg-init-memory.bin').read_bytes()
    hdr = 0x353508
    count = struct.unpack_from('<I', data, hdr + 8)[0]
    starts = [hdr + struct.unpack_from('<i', data, hdr + 12 + i * 8)[0] for i in range(count)]
    db = sqlite3.connect(OUT / 'code-index.sqlite')
    db.executescript('''DROP TABLE IF EXISTS functions; DROP TABLE IF EXISTS refs;
      DROP TABLE IF EXISTS calls; DROP TABLE IF EXISTS strings;
      CREATE TABLE functions(start INTEGER PRIMARY KEY, upper_bound INTEGER);
      CREATE TABLE refs(pc INTEGER, function INTEGER, target INTEGER);
      CREATE TABLE calls(pc INTEGER, function INTEGER, target INTEGER, kind TEXT);
      CREATE TABLE strings(address INTEGER PRIMARY KEY, text TEXT);''')
    strings = [(m.start(), m.group().decode()) for m in re.finditer(rb'[ -~]{3,}', data[:0x353508])]
    db.executemany('INSERT INTO strings VALUES (?,?)', strings)
    db.executemany('INSERT INTO functions VALUES (?,?)', zip(starts[:-1], starts[1:]))
    refs, calls = [], []
    cs = Cs(CS_ARCH_X86, CS_MODE_64)
    for start, end in zip(starts[:-1], starts[1:]):
        for address, size, mnemonic, operands in cs.disasm_lite(data[start:end], start):
            if mnemonic in ('call', 'jmp') and operands.startswith('0x'):
                calls.append((address, start, int(operands, 16), mnemonic))
            if 'rip' in operands:
                match = re.search(r'\[rip(?: ([+-]) (0x[0-9a-f]+))?\]', operands)
                if match:
                    displacement = int(match[2], 16) if match[2] else 0
                    if match[1] == '-':
                        displacement = -displacement
                    refs.append((address, start, address + size + displacement))
    db.executemany('INSERT INTO calls VALUES (?,?,?,?)', calls)
    db.executemany('INSERT INTO refs VALUES (?,?,?)', refs)
    db.executescript('CREATE INDEX refs_target ON refs(target); CREATE INDEX calls_target ON calls(target); CREATE INDEX refs_function ON refs(function); CREATE INDEX calls_function ON calls(function);')
    db.commit()
    print({'functions': len(starts) - 1, 'strings': len(strings), 'references': len(refs), 'direct_calls_and_jumps': len(calls)})


if __name__ == '__main__':
    main()
