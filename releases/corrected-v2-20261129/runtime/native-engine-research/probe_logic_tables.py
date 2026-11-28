"""Load available bundled CSVs through original parser and table constructors.

The application static initialization is incomplete at the locale constructor;
known CSV/string constructors are invoked explicitly. Missing packed resources
are reported, never replaced with invented tables.
"""
import json
import struct

from engine_runtime import EngineRuntime, OUT, HEAP


def prepare_runtime():
    runtime = EngineRuntime()
    statics = runtime.initialize_statics()
    for offset in (0x1131810, 0x11327b0, 0x12c62d0, 0x116af10, 0x1163b30):
        runtime.call(offset)
    manager = runtime.alloc(16)
    runtime.call(0xedbca0, manager)
    runtime.call(0x11341c0, manager)
    array = runtime.call(0xeba100)
    return runtime, statics, manager, array


def main():
    checkpoint = OUT / 'tables-checkpoint'
    saved = json.loads(checkpoint.with_suffix('.json').read_text()) if checkpoint.with_suffix('.json').exists() else {}
    if saved.get('metadata', {}).get('configuration') == 'native-packed-policy-v2':
        runtime = EngineRuntime()
        state = runtime.restore(checkpoint)
        statics, manager, array = state['statics'], state['manager'], state['array']
        records = state['records']
    else:
        runtime, statics, manager, array = prepare_runtime()
        records = []
    count = struct.unpack('<I', runtime.uc.mem_read(array + 12, 4))[0]
    for index in range(len(records), count):
        node = runtime.read64(runtime.read64(array) + index * 8)
        name = runtime.string_value(node + 8).decode()
        kind = struct.unpack('<I', runtime.uc.mem_read(node + 24, 4))[0]
        path = OUT / 'decoded-assets' / name
        record = {'index': index, 'path': name}
        if runtime.call(0xe86700, kind):
            record.update(status='provided_by_packed_asset', type_id=kind,
                          evidence='original resource-type selector 0xe86700')
            records.append(record)
            continue
        if not path.exists():
            record['status'] = 'missing_packed_resource'
            records.append(record)
            continue
        try:
            raw = path.read_bytes()
            csv = runtime.alloc(0x68)
            runtime.call(0x1131ba0, csv, runtime.put(raw), len(raw), runtime.string(name),
                         instructions=300_000_000, seconds=20)
            runtime.call(0xebbc00, array, index, csv, instructions=300_000_000, seconds=20)
            record.update(status='loaded', csv_object=hex(csv))
        except Exception as exc:
            record.update(status='failed', error=str(exc), diagnostics=runtime.events[-5:])
            records.append(record)
            print(json.dumps(record), flush=True)
            break
        records.append(record)
        runtime.save(checkpoint, {'statics': statics, 'manager': manager, 'array': array,
                                 'records': records, 'configuration': 'native-packed-policy-v2'})
        print(f'{index}: loaded {name}', flush=True)
    report = {'scope': 'Original CSV parser and table construction; not full cross-reference finalization or battle',
              'static_initialization_last': statics[-1], 'records': records,
              'imports': dict(runtime.import_counts), 'allocated': runtime.cursor - HEAP}
    (OUT / 'logic-tables-probe.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
