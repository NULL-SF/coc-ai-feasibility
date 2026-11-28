"""Trace command-factory dispatch only; stop before every call or return.

No constructors, allocators, imports or battle logic are executed. Number range
is an explicit search bound, not a claim to cover all valid command IDs.
"""
import json
import pathlib
import struct

from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from unicorn import Uc, UC_ARCH_X86, UC_MODE_64, UC_HOOK_CODE, UcError
from unicorn.x86_const import UC_X86_REG_RDI, UC_X86_REG_RSP, UC_X86_REG_RIP

OUT = pathlib.Path(__file__).resolve().parent / 'international-18.647.5'
BASE, STACK = 0x10000000, 0x80000000
ENTRY, ALLOCATOR = 0xe04dc0, 0x17ce6f0


def main():
    data = (OUT / 'libg-init-memory.bin').read_bytes()
    uc = Uc(UC_ARCH_X86, UC_MODE_64)
    uc.mem_map(BASE, (len(data) + 4095) & ~4095)
    uc.mem_write(BASE, data)
    uc.mem_map(STACK - 0x10000, 0x10000)
    cs = Cs(CS_ARCH_X86, CS_MODE_64)
    cache, result = {}, {}

    def hook(engine, address, size, user):
        offset = address - BASE
        if offset not in cache:
            ins = next(cs.disasm(bytes(engine.mem_read(address, size)), offset))
            cache[offset] = (ins.mnemonic, ins.op_str)
        mnemonic, operands = cache[offset]
        if mnemonic == 'call' or mnemonic == 'ret':
            result.update(stop=mnemonic, offset=hex(offset), operand=operands,
                          rdi=engine.reg_read(UC_X86_REG_RDI))
            engine.emu_stop()
        # Indirect jumps are allowed only inside the known factory bounds;
        # the next hook verifies their resolved destination before execution.
        elif not ENTRY <= offset < 0xe06360:
            result.update(stop='outside_factory', offset=hex(offset))
            engine.emu_stop()

    uc.hook_add(UC_HOOK_CODE, hook)
    records, groups = [], {}
    for command in range(10001):
        result = {}
        uc.reg_write(UC_X86_REG_RSP, STACK - 8)
        uc.reg_write(UC_X86_REG_RDI, command)
        uc.mem_write(STACK - 8, struct.pack('<Q', 0))
        try:
            uc.emu_start(BASE + ENTRY, BASE + 0xe06360, count=500)
        except UcError as exc:
            result.update(stop='emulation_error', error=str(exc))
        if not result:
            result.update(stop='budget_or_end', pc=hex(uc.reg_read(UC_X86_REG_RIP)))
        # Direct call operands are disassembled in module-relative coordinates.
        if result.get('stop') == 'call' and result.get('operand') == hex(ALLOCATOR):
            record = {'command_id': command, 'allocation_call_offset': result['offset'],
                      'requested_bytes': result['rdi']}
            records.append(record)
        else:
            key = (result.get('stop'), result.get('offset'), result.get('operand'))
            group = groups.setdefault(key, {'count': 0, 'example_ids': [], 'stop': result})
            group['count'] += 1
            if len(group['example_ids']) < 8:
                group['example_ids'].append(command)
    report = {'scope': 'original factory dispatch traced up to first call only',
              'entry_offset': hex(ENTRY), 'searched_ids_inclusive': [0, 10000],
              'limitations': 'Allocation paths are candidates; no command semantics or constructors validated. Debug-gated paths may depend on uninitialized globals.',
              'allocation_paths': records, 'other_path_groups': list(groups.values())}
    (OUT / 'command-dispatch-probe.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'allocation_path_count': len(records), 'sample': records[:20],
                      'other_paths': list(groups.values())}, indent=2))


if __name__ == '__main__':
    main()
