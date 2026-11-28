"""Print one indexed native function and annotations from the local code index."""
import argparse
import pathlib
import sqlite3

from capstone import Cs, CS_ARCH_X86, CS_MODE_64

OUT = pathlib.Path(__file__).resolve().parent / 'international-18.647.5'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('addresses', nargs='+', type=lambda x: int(x, 0))
    parser.add_argument('--max-bytes', type=int, default=8192)
    args = parser.parse_args()
    data = (OUT / 'libg-init-memory.bin').read_bytes()
    db = sqlite3.connect(OUT / 'code-index.sqlite')
    cs = Cs(CS_ARCH_X86, CS_MODE_64)
    for address in args.addresses:
        row = db.execute('SELECT start,upper_bound FROM functions WHERE start<=? ORDER BY start DESC LIMIT 1', (address,)).fetchone()
        if row is None:
            continue
        start, end = row
        print(f'FUNCTION {start:#x}, next unwind start {end:#x}')
        refs = dict(db.execute('SELECT r.pc,s.text FROM refs r JOIN strings s ON s.address=r.target WHERE r.function=?', (start,)))
        for i in cs.disasm(data[start:min(end, start + args.max_bytes)], start):
            suffix = ' ; ' + repr(refs[i.address]) if i.address in refs else ''
            print(f'{i.address:08x}: {i.mnemonic} {i.op_str}{suffix}')


if __name__ == '__main__':
    main()
