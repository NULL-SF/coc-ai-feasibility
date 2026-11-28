"""Combine original CSV and packed assets, then probe battle prerequisites."""
import json
import struct

from engine_runtime import EngineRuntime, OUT
from probe_packed_assets import load_indexes
from engine_runtime import BASE
from unicorn.x86_const import UC_X86_REG_RAX, UC_X86_REG_RCX


def main():
    runtime = EngineRuntime()
    progress = OUT / 'references-progress-checkpoint'
    progress_state = json.loads(progress.with_suffix('.json').read_text()).get('metadata', {}) if progress.with_suffix('.json').exists() else {}
    ready = progress if progress_state.get('reference_init_version') == 2 else OUT / 'resources-ready-checkpoint'
    cached = ready.with_suffix('.json').exists()
    state = runtime.restore(ready if cached else OUT / 'tables-checkpoint')
    report = {'scope': 'Original asset integration and GameMode construction; no completed battle'}
    try:
        if state.get('configuration') != 'native-packed-policy-v2':
            raise RuntimeError('Rebuild CSV checkpoint using native packed-resource policy first')
        if cached:
            system, shared = state['system'], state['shared']
            report.update(state['resource_report'])
        else:
            system, shared, registrations, indexes = load_indexes(runtime)
            report.update(registrations=registrations, indexes=indexes)
            context = runtime.alloc(0x40)
            runtime.uc.mem_write(context + 0x20, struct.pack('<f', 1.0))
            runtime.call(0x1171170, system, context, instructions=300_000_000, seconds=20)
            adapter = runtime.alloc(16)
            slot = runtime.alloc(8)
            runtime.write64(slot, shared)
            runtime.call(0xedbd30, adapter, slot)
            runtime.call(0x11341d0, adapter)
            runtime.fragment(0x777059, 0x777063)
            report['packed_table_loads'] = []
            for address in (0xe89d90, 0xe89dc0, 0xe89db0, 0xe89da0):
                runtime.call(address, instructions=1_000_000_000, seconds=40)
                report['packed_table_loads'].append(hex(address))
            state = dict(state, system=system, shared=shared, resource_report=dict(report))
            runtime.save(ready, state)
        if state.get('reference_init_version') != 2:
            # Client globals are initialized in an earlier application stage;
            # the main resource loop explicitly skips type 32 afterwards.
            runtime.call(0xe87770, 32, 0, instructions=2_000_000_000, seconds=50, slices=4)
            state = dict(state, reference_init_version=2, reference_passes=[])
            report['client_globals_initialized'] = True
        if runtime.read64(BASE + 0x195f360) == 0:
            # The original engine provides a genuine sc3dNullContext backend.
            renderer = runtime.alloc(16)
            runtime.call(0x11cea50, renderer)
            runtime.fragment(0x11ca8cc, 0x11ca909, {
                UC_X86_REG_RAX: runtime.read64(renderer),
                UC_X86_REG_RCX: runtime.read64(renderer + 8),
            })
            state = dict(state, null_renderer_shared=renderer)
            report['renderer_backend'] = 'original sc3dNullContext'
        report['reference_passes'] = state.get('reference_passes', [])
        done = {(row['function'], row['type_id']) for row in report['reference_passes']}
        for function in (0xe87770, 0xe87790):
            for kind in range(119):
                if kind == 32 or (hex(function), kind) in done:
                    continue
                if kind % 10 == 0 or kind in (3, 85, 89, 118):
                    runtime.save(progress, dict(state, reference_passes=report['reference_passes']))
                print(f'reference pass {function:#x}, type {kind}', flush=True)
                runtime.call(function, kind, 0, instructions=8_000_000_000, seconds=50, slices=8)
                report['reference_passes'].append({'function': hex(function), 'type_id': kind})
        runtime.call(0xe877b0, 0, instructions=300_000_000, seconds=20)
        mode = runtime.alloc(0x98)
        runtime.call(0x102da60, mode)
        report['game_mode_constructor'] = 'returned'
        report['game_mode_pointer'] = hex(mode)
        runtime.save(OUT / 'battle-initialization-checkpoint', dict(state, system=system,
                     shared=shared, mode=mode, references_finalized=True))
    except Exception as exc:
        report['error'] = str(exc)
    report.update(events=runtime.events[-10:], imports=dict(runtime.import_counts))
    (OUT / 'battle-initialization-probe.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
