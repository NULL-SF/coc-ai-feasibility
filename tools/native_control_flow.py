"""Recover bounded native control flow, including branches after early returns.

Follow direct in-range jumps; calls are dependencies, not inlined. Indirect
jumps and outgoing tail branches remain explicit for subsequent resolution.
"""
import argparse
import hashlib
import json
from pathlib import Path

import capstone
from capstone.x86 import X86_OP_IMM


def recover(code, start, end, *, indirect_targets=None, entry_points=()):
    if end <= start or len(code) != end-start:
        raise ValueError('Supply the complete bounded address range')
    decoder = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    decoder.detail = True
    indirect_targets = {} if indirect_targets is None else indirect_targets
    for site, targets in indirect_targets.items():
        if not start <= site < end or not targets or any(not start <= target < end for target in targets):
            raise ValueError("Indirect branch targets must lie inside the supplied function range")
    if any(not start<=entry<end for entry in entry_points):raise ValueError('Extra entries must lie inside the function range')
    pending = [start,*entry_points]
    instructions = {}
    exits = []
    while pending:
        address = pending.pop()
        while start <= address < end and address not in instructions:
            decoded = list(decoder.disasm(code[address-start:], address, count=1))
            if not decoded:
                raise ValueError(f'Cannot decode reachable instruction at {address:#x}')
            instruction = decoded[0]
            if instruction.mnemonic in ('int3', 'ud2'):
                raise ValueError(f'Reachable trap at {address:#x}; inspect function bounds/semantics')
            direct = (instruction.operands[0].imm if instruction.operands and instruction.operands[0].type == X86_OP_IMM else None)
            row = dict(address=hex(address), size=instruction.size, bytes=instruction.bytes.hex(),
                       mnemonic=instruction.mnemonic, operands=instruction.op_str)
            instructions[address] = row
            following = address+instruction.size
            if instruction.group(capstone.CS_GRP_CALL):
                row['call_target'] = hex(direct) if direct is not None else None
            if instruction.group(capstone.CS_GRP_RET):
                exits.append(dict(address=hex(address), kind='return'))
                break
            if instruction.group(capstone.CS_GRP_JUMP):
                row['branch_target'] = hex(direct) if direct is not None else None
                if direct is None:
                    targets = indirect_targets.get(address)
                    if targets is None:
                        exits.append(dict(address=hex(address), kind='unresolved_indirect_branch', operands=instruction.op_str))
                    else:
                        row['resolved_branch_targets'] = [hex(t) for t in targets]
                        pending.extend(targets)
                elif start <= direct < end:
                    pending.append(direct)
                else:
                    exits.append(dict(address=hex(address), kind='outgoing_branch', target=hex(direct)))
                if instruction.mnemonic == 'jmp':
                    break
            address = following
            if address == end:
                exits.append(dict(address=hex(address), kind='range_fallthrough'))
    if any(site not in instructions or 'resolved_branch_targets' not in instructions[site] for site in indirect_targets):
        raise ValueError('Resolved branch mappings must name reachable indirect jump instructions')
    return dict(start=hex(start), end=hex(end), code_sha256=hashlib.sha256(code).hexdigest(),
                instructions=[instructions[a] for a in sorted(instructions)], exits=exits,
                direct_calls=sorted({r['call_target'] for r in instructions.values() if r.get('call_target') is not None}),
                indirect_call_sites=[r['address'] for r in instructions.values() if 'call_target' in r and r['call_target'] is None])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, default=Path('native-engine-research/international-18.647.5/libg-init-memory.bin'))
    parser.add_argument('--start', type=lambda x: int(x, 0), required=True)
    parser.add_argument('--end', type=lambda x: int(x, 0), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    image = args.image.read_bytes()
    report = recover(image[args.start:args.end], args.start, args.end)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(instructions=len(report['instructions']), direct_calls=len(report['direct_calls']), indirect_calls=len(report['indirect_call_sites']), exits=report['exits'])))


if __name__ == '__main__':
    main()
