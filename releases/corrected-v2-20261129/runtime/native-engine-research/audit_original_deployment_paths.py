"""Read-only audit of live decrypted deployment code; never invokes gameplay functions."""
import argparse
import hashlib
import json
from pathlib import Path
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86 import X86_OP_MEM, X86_REG_RIP
from android_native_bridge import AndroidNativeRuntime
from engine_runtime import ROOT


def audit(pid):
    runtime = AndroidNativeRuntime(pid)
    disassembler = Cs(CS_ARCH_X86, CS_MODE_64)
    disassembler.detail = True
    report = {'pid': pid, 'version': '18.647.5', 'read_only': True,
              'official_client_reference': False, 'functions': {}}
    try:
        for label, start, length in [('troop_json_loader', 0xe124b0, 0x1f2),
                                     ('troop_execute_and_helpers', 0xe11a10, 0x875),
                                     ('avatar_special_unit_selector', 0xd54ae0, 0x73),
                                     ('hero_json_loader', 0xe13080, 0x300),
                                     ('ability_json_loader', 0xe2b710, 0x200),
                                     ('native_touch_begin', 0xbf4550, 0xe0),
                                     ('native_touch_move', 0xbf4630, 0x100),
                                     ('native_touch_end', 0xbf4730, 0x100)]:
            code = bytes(runtime.mem_read(runtime.base + start, length))
            instructions = list(disassembler.disasm(code, start))
            references = []
            for ins in instructions:
                if ins.mnemonic != 'lea':
                    continue
                for operand in ins.operands:
                    if operand.type != X86_OP_MEM or operand.mem.base != X86_REG_RIP:
                        continue
                    address = ins.address + ins.size + operand.mem.disp
                    try:
                        raw = bytes(runtime.mem_read(runtime.base + address, 96)).split(b'\0', 1)[0]
                        if raw and all(32 <= c < 127 for c in raw):
                            references.append({'instruction': hex(ins.address), 'address': hex(address),
                                               'text': raw.decode('ascii')})
                    except Exception:
                        pass
            report['functions'][label] = {
                'offset': hex(start), 'length': length, 'live_code_sha256': hashlib.sha256(code).hexdigest(),
                'string_references': references,
                'disassembly': [f'{i.address:#x}: {i.mnemonic} {i.op_str}' for i in instructions]}
        report['findings'] = {
            'troop_json_fields': ['base', 'd', 'x', 'y', 'a', 's'],
            'a_storage': 'byte +0x20; read by original execute path; semantics require dynamic validation',
            's_storage': 'int32 +0x24; passed to original avatar helper 0xd54ae0; semantics require dynamic validation',
            'current_adapter': 'Hardcodes a=false,s=0; does not expose alliance/siege selection',
            'touch_events': 'Original methods copy 0x58-byte events and call original dispatch; complete event layout not recovered',
            'not_completed': ['native HUD initialization', 'attacking clan castle deployment verification',
                              'siege selection/deployment/unload verification', 'all hero/equipment ability verification']}
        return report
    finally:
        runtime.session.detach()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pid', type=int)
    parser.add_argument('--output', type=Path, default=ROOT / 'android-runtime/original-deployment-path-audit.json')
    args = parser.parse_args()
    result = audit(args.pid)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'findings': result['findings'],
                      'loader_strings': result['functions']['troop_json_loader']['string_references']}, indent=2))
