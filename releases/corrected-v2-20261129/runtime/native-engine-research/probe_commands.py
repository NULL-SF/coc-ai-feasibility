"""Construct commands with the recovered output-parameter factory.

The neighboring legacy factory has different IDs. Never mix their namespaces.
Command type getters are executed to check each requested-to-object mapping.
"""
import json
import sqlite3

from engine_runtime import EngineRuntime, OUT, BASE


def main():
    runtime = EngineRuntime()
    statics = runtime.initialize_statics()
    result = runtime.alloc(8)
    records = []
    db = sqlite3.connect(OUT / 'code-index.sqlite')
    for command in range(10001):
        runtime.write64(result, 0)
        try:
            runtime.call(0xe02c60, result, command)
            obj = runtime.read64(result)
            if not obj:
                continue
            vtable = runtime.read64(obj)
            entries = [runtime.read64(vtable + i * 8) - BASE for i in range(13)]
            actual = runtime.call(entries[4], obj)
            anchors = []
            for slot in (3, 7, 8):
                for text, in db.execute('SELECT s.text FROM refs r JOIN strings s ON s.address=r.target WHERE r.function=?', (entries[slot],)):
                    if len(text) > 3:
                        anchors.append({'slot': slot, 'text': text})
            records.append({'requested_id': command, 'returned_type': actual,
                'object_bytes': runtime.allocations.get(obj), 'vtable_offset': hex(vtable - BASE),
                'virtual_functions': [hex(x) for x in entries], 'semantic_anchors': anchors})
        except Exception as exc:
            records.append({'requested_id': command, 'error': str(exc)})
            # Each factory call is independent; failed construction is reported.
            continue
    report = {'factory_offset': '0xe02c60', 'calling_convention': 'output pointer in RDI, command ID in ESI',
              'searched_ids_inclusive': [0, 10000], 'initialization_last': statics[-1],
              'commands': records, 'limitations': 'Construction and type getter only; execution and gameplay preconditions remain unvalidated.'}
    (OUT / 'current-command-objects.json').write_text(json.dumps(report, indent=2))
    interesting = [x for x in records if any('LogicPlace' in y['text'] for y in x.get('semantic_anchors', []))]
    print(json.dumps({'constructed': sum('returned_type' in x for x in records),
                      'type_mismatches': [x for x in records if 'returned_type' in x and x['returned_type'] != x['requested_id']],
                      'errors': [x for x in records if 'error' in x], 'placement_commands': interesting}, indent=2))


if __name__ == '__main__':
    main()
