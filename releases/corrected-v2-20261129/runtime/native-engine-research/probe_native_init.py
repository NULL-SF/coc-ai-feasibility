"""Bounded x86_64 ELF initialization probe in Unicorn, never host dlopen.

Only relocation, private memory, basic memory operations and mprotect are
modeled. Unknown imports/syscalls stop the probe instead of inventing results.
The original APK and ELF files are never modified.
"""
import hashlib
import json
import pathlib
import struct
import argparse
from collections import Counter

from elftools.elf.elffile import ELFFile
from unicorn import Uc, UcError, UC_ARCH_X86, UC_MODE_64, UC_HOOK_CODE, UC_HOOK_MEM_INVALID
from unicorn.x86_const import *
from unicorn import UC_HOOK_INSN

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIB = ROOT / 'apk-samples/extracted/international-18.647.5/lib/x86_64/libg.so'
OUT = ROOT / 'native-engine-research/international-18.647.5'
BASE, STUB, TLS, STOP, STACK = 0x10000000, 0x70000000, 0x71000000, 0x73000000, 0x80000000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instructions', type=int, default=5_000_000)
    parser.add_argument('--seconds', type=int, default=10)
    options = parser.parse_args()
    raw = LIB.read_bytes()
    with LIB.open('rb') as f:
        elf = ELFFile(f)
        loads = [dict(s.header) for s in elf.iter_segments() if s['p_type'] == 'PT_LOAD']
        dynamic = next(s for s in elf.iter_segments() if s['p_type'] == 'PT_DYNAMIC')
        tags = {t.entry.d_tag: t.entry.get('d_ptr', t.entry.get('d_val')) for t in dynamic.iter_tags()}

    def offset(va):
        for s in loads:
            if s['p_vaddr'] <= va < s['p_vaddr'] + s['p_filesz']:
                return s['p_offset'] + va - s['p_vaddr']
        raise ValueError(hex(va))

    uc = Uc(UC_ARCH_X86, UC_MODE_64)
    size = (max(s['p_vaddr'] + s['p_memsz'] for s in loads) + 0xfff) & ~0xfff
    uc.mem_map(BASE, size)
    for s in loads:
        uc.mem_write(BASE + s['p_vaddr'], raw[s['p_offset']:s['p_offset'] + s['p_filesz']])
    uc.mem_map(STUB, 0x10000)
    uc.mem_map(TLS, 0x10000)
    uc.mem_map(STOP, 0x1000)
    uc.mem_map(STACK - 0x100000, 0x100000)
    uc.reg_write(UC_X86_REG_FS_BASE, TLS)
    uc.mem_write(TLS + 0x28, struct.pack('<Q', 0x123456789abcdef0))
    uc.reg_write(UC_X86_REG_RSP, STACK - 8)
    uc.mem_write(STACK - 8, struct.pack('<Q', STOP))
    symbols, relocations = {}, Counter()

    def symbol(index):
        pos = offset(tags['DT_SYMTAB']) + index * tags['DT_SYMENT']
        name, info, other, shndx, value, sz = struct.unpack_from('<IBBHQQ', raw, pos)
        start = offset(tags['DT_STRTAB']) + name
        return raw[start:raw.index(b'\0', start)].decode('utf-8', 'replace'), shndx, value

    for table, length in [('DT_RELA', 'DT_RELASZ'), ('DT_JMPREL', 'DT_PLTRELSZ')]:
        start = offset(tags[table])
        for pos in range(start, start + tags[length], 24):
            dest, info, addend = struct.unpack_from('<QQq', raw, pos)
            kind, idx = info & 0xffffffff, info >> 32
            relocations[kind] += 1
            if kind == 8:
                value = BASE + addend
            elif kind in (1, 6, 7):
                name, section, value = symbol(idx)
                if section:
                    value += BASE
                else:
                    value = STUB + idx * 16
                    symbols[value] = name
                    uc.mem_write(value, b'\xc3')
                if kind == 1:
                    value += addend
            else:
                raise ValueError('Unsupported relocation ' + str(kind))
            uc.mem_write(BASE + dest, struct.pack('<Q', value & 0xffffffffffffffff))

    report = {'scope': 'bounded ELF DT_INIT emulation; not a battle or full Android runtime',
              'input_sha256': hashlib.sha256(raw).hexdigest(), 'base': hex(BASE),
              'relocations': dict(relocations), 'events': [], 'termination': 'instruction/time budget',
              'instruction_budget': options.instructions, 'timeout_seconds': options.seconds}

    def args():
        return [uc.reg_read(r) for r in (UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX)]

    def stop(reason):
        report['termination'] = reason
        uc.emu_stop()

    def external(uc, address, length, user):
        name = symbols.get(address, 'unknown_stub')
        a, b, c = args()
        report['events'].append({'kind': 'import', 'name': name, 'arguments': [hex(a), hex(b), hex(c)]})
        if name in ('memcpy', 'memmove', '__memcpy_chk', '__memmove_chk') and c <= size:
            uc.mem_write(a, bytes(uc.mem_read(b, c)))
            uc.reg_write(UC_X86_REG_RAX, a)
        elif name in ('memset', '__memset_chk') and c <= size:
            uc.mem_write(a, bytes([b & 255]) * c)
            uc.reg_write(UC_X86_REG_RAX, a)
        else:
            stop('unmodeled import: ' + name)

    def syscall(uc, user):
        number = uc.reg_read(UC_X86_REG_RAX)
        a, b, c = args()
        report['events'].append({'kind': 'syscall', 'number': number, 'arguments': [hex(a), hex(b), hex(c)]})
        if number == 10 and BASE <= a and a + b <= BASE + size:
            # Private emulator memory is already mapped RWX. No host syscall.
            uc.reg_write(UC_X86_REG_RAX, 0)
        else:
            stop('unmodeled syscall: ' + str(number))

    def invalid(uc, access, address, length, value, user):
        report['events'].append({'kind': 'invalid_memory', 'access': access, 'address': hex(address), 'pc': hex(uc.reg_read(UC_X86_REG_RIP))})
        report['termination'] = 'invalid memory'
        return False

    uc.hook_add(UC_HOOK_CODE, external, begin=STUB, end=STUB + 0xffff)
    uc.hook_add(UC_HOOK_CODE, lambda *a: stop('DT_INIT returned'), begin=STOP, end=STOP)
    uc.hook_add(UC_HOOK_INSN, syscall, None, 1, 0, UC_X86_INS_SYSCALL)
    uc.hook_add(UC_HOOK_MEM_INVALID, invalid)
    jni = BASE + 0x13153c0
    before = bytes(uc.mem_read(jni, 160))
    try:
        uc.emu_start(BASE + tags['DT_INIT'], STOP + 1, timeout=options.seconds * 1_000_000, count=options.instructions)
    except UcError as exc:
        report['error'] = str(exc)
    report['last_pc'] = hex(uc.reg_read(UC_X86_REG_RIP))
    after = bytes(uc.mem_read(jni, 160))
    report['jni_sample_changed'] = before != after
    report['jni_sample_before'] = before[:32].hex()
    report['jni_sample_after'] = after[:32].hex()
    if before != after:
        dst = OUT / 'libg-init-memory.bin'
        dst.write_bytes(bytes(uc.mem_read(BASE, size)))
        report['derived_memory_image'] = str(dst)
        report['derived_memory_note'] = 'Memory snapshot, not a runnable ELF and not proof of complete initialization.'
    (OUT / 'native-init-probe.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
