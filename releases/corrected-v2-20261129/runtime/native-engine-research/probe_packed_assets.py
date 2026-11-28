"""Exercise original runtime asset index parsing and asset-map integration."""
import json
import sqlite3
import struct
import zipfile

from engine_runtime import EngineRuntime, ROOT, OUT, BASE
from unicorn import UC_HOOK_CODE
from unicorn.x86_const import UC_X86_REG_R14, UC_X86_REG_RAX


def register_types(runtime):
    db = sqlite3.connect(OUT / 'code-index.sqlite')
    image = (OUT / 'libg-init-memory.bin').read_bytes()
    candidates = list(db.execute('''SELECT DISTINCT c.function FROM calls c
        JOIN functions f ON f.start=c.function WHERE c.target=0x11697a0
        AND f.upper_bound-f.start<=256
        AND EXISTS(SELECT 1 FROM calls g WHERE g.function=c.function AND g.target=0x17ce6b0)'''))
    records = []
    for address, in candidates:
        # Common no-argument, lazily guarded type getter prologue.
        if image[address:address + 4] != bytes.fromhex('500fb605'):
            continue
        try:
            pointer = runtime.call(address)
            records.append({'function': hex(address), 'type_pointer': hex(pointer), 'status': 'returned'})
        except Exception as exc:
            records.append({'function': hex(address), 'status': 'failed', 'error': str(exc)})
            break
    return records


def load_indexes(runtime):
    registrations = register_types(runtime)
    # Shared object construction observed inline at 0x776bc7..0x776bef.
    control = runtime.alloc(0x210)
    runtime.write64(control, BASE + 0x17e6468)
    system = control + 0x18
    allocator = runtime.alloc(0x70)
    runtime.call(0x1155b60, allocator, runtime.put(b'RuntimeAsset\0'))
    runtime.call(0x1170410, system, allocator)
    runtime.call(0x11714d0, system, 0)
    # Run original inline deserializer registration, including referenced visual types.
    # Input R14 points to the system pointer, as observed in 0x776c65.
    system_slot = runtime.alloc(8)
    runtime.write64(system_slot, system)
    runtime.fragment(0x776cbb, 0x776ff1, {UC_X86_REG_R14: system_slot})
    records = []
    names = ['data/assetdata.scindex', 'csv/assets_logic.scindex', 'csv/particle_emitters_logic.scindex',
             'logic/capital_decos_logic.scindex', 'logic/decos_logic.scindex',
             'logic/effects_logic.scindex']
    with zipfile.ZipFile(ROOT / 'apk-samples/international-18.647.5.apk') as archive:
        for name in names:
            runtime.call(0x1171b20, system, runtime.put(name.encode() + b'\0'))
            end = runtime.read64(system + 0x18)
            entry = runtime.read64(end - 8)
            raw = archive.read('assets/' + name)
            blob = runtime.alloc(0x30)
            runtime.write64(blob + 0x18, runtime.put(raw))
            runtime.write64(blob + 0x28, len(raw))
            success = []
            handle = runtime.uc.hook_add(UC_HOOK_CODE,
                lambda uc, *_: success.append(bool(uc.reg_read(UC_X86_REG_RAX) & 255)),
                begin=BASE + 0x1171105, end=BASE + 0x1171105)
            try:
                runtime.call(0x1171010, system, entry, blob, instructions=300_000_000, seconds=20)
            finally:
                runtime.uc.hook_del(handle)
            if success != [True]:
                raise RuntimeError({'index': name, 'original_read_result': success})
            index = runtime.read64(entry + 0x30)
            records.append({'path': name, 'index': hex(index),
                'original_read_result': True,
                'first_vector_elements': (runtime.read64(index + 0x60) - runtime.read64(index + 0x58)) // 8,
                'header_counts': list(struct.unpack_from('<II', raw, 20))})
    shared = runtime.alloc(16)
    runtime.write64(shared, system)
    runtime.write64(shared + 8, control)
    return system, shared, registrations, records


def main():
    runtime = EngineRuntime()
    statics = runtime.initialize_statics()
    for address in (0x1131810, 0x11327b0, 0x12c62d0, 0x116af10, 0x1163b30):
        runtime.call(address)
    report = {'static_initialization_last': statics[-1]}
    try:
        system, shared, registrations, records = load_indexes(runtime)
        report.update(type_registrations=registrations, indexes=records)
        context = runtime.alloc(0x40)
        runtime.uc.mem_write(context + 0x20, struct.pack('<f', 1.0))
        runtime.call(0x1171170, system, context, instructions=300_000_000, seconds=20)
        report['integration'] = 'returned'
        runtime.save(OUT / 'packed-assets-checkpoint', {'system': system, 'shared': shared, 'context': context})
    except Exception as exc:
        report['error'] = str(exc)
    report.update(events=runtime.events[-10:], imports=dict(runtime.import_counts))
    (OUT / 'packed-assets-probe.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
