"""Read-only observations of actual original-code execution and modeled imports."""
import collections
import hashlib
import json
import zipfile
from pathlib import Path
from unicorn import UC_HOOK_CODE
from battle_environment import BattleEnvironment
from engine_runtime import OUT, ROOT, BASE

FUNCTIONS={'tick':0x102eb00,'combat_update':0xf96db0,
           'place_attacker_execute':0xe11a10,'cast_spell_execute':0xdfc1b0,
           'hitpoint_damage':0xf62080,'native_checksum':0x1031c60}

def main():
    scenario=json.loads((OUT/'matrix/scenarios/spell-26000000-level-1.json').read_text())
    env=BattleEnvironment(scenario);runtime=env.runtime
    before=runtime.import_counts.copy();counts=collections.Counter()
    for name,offset in FUNCTIONS.items():
        def observed(uc,address,size,user,name=name):counts[name]+=1
        runtime.uc.hook_add(UC_HOOK_CODE,observed,begin=BASE+offset,end=BASE+offset)
    snapshot=(OUT/'libg-init-memory.bin').read_bytes()
    functions=[]
    for name,offset in FUNCTIONS.items():
        actual=bytes(runtime.uc.mem_read(BASE+offset,256))
        original=snapshot[offset:offset+256]
        functions.append({'name':name,'offset':hex(offset),'first_256_bytes_sha256':hashlib.sha256(actual).hexdigest(),
                          'matches_dt_init_snapshot':actual==original})
    frames=[env.observe()];actions={a['step']:a for a in scenario['actions']}
    for step in range(16000):
        if step in actions:env.queue(actions[step])
        ended=env.step()
        if step%100==0 or ended:frames.append(env.observe())
        if ended:break
    imports=dict(sorted((runtime.import_counts-before).items()))
    apk=ROOT/'apk-samples/international-18.647.5.apk'
    with zipfile.ZipFile(apk) as z:
        render_assets=[{'path':i.filename,'bytes':i.file_size,'prefix_hex':z.read(i.filename)[:32].hex()}
                       for i in z.infolist() if i.filename in ['assets/sc/chr_barbarian.sc','assets/sc/chr_barbarian_0.sctx','assets/sc/buildings.sc','assets/sc/characters.sc']]
        extensions=collections.Counter(Path(i.filename).suffix for i in z.infolist() if i.filename.startswith('assets/'))
    report={'scope':'Read-only audit of one original-code attack with a spell; not an official reference comparison',
            'native_entry_counts':dict(counts),'native_function_code':functions,
            'all_observed_function_code_matches_snapshot':all(x['matches_dt_init_snapshot'] for x in functions),
            'battle_import_call_deltas':imports,'custom_import_overrides':list(runtime.overrides),
            'command_results':env.commands,'final_frame':frames[-1],
            'rendering':{'official_renderer_executed':False,'backend':'original sc3dNullContext, not rasterization',
                         'browser_renderer':'custom Canvas shapes; building sizes and colors partly hardcoded, not reverse-engineered official visuals',
                         'apk_asset_extension_counts':dict(extensions),'original_asset_samples':render_assets},
            'boundary_replacements':['C/C++ allocator, strings, numeric parsing, formatting, sorting, single-thread locks and guard services modeled in engine_runtime.py',
                                     'sincosf uses host Python math then float32; Android bit equivalence not validated',
                                     'Quago SDK metadata recorded locally instead of JNI delivery',
                                     'process clock fixed; events calendar explicitly empty; scenario optional inputs largely zero/empty'],
            'validation_limits':['Repeated native checksums compare the same isolated runtime, not official live execution.',
                                 'CSV comparisons share provenance with input assets; they verify extraction/loading/field interpretation, not independent official correctness.',
                                 'Selected initialization blocks are invoked explicitly, and full Android startup is not reproduced.',
                                 'APK-bundled resources may differ from server hot-update data.']}
    (OUT/'execution-boundary-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:report[k] for k in ['native_entry_counts','all_observed_function_code_matches_snapshot','battle_import_call_deltas']},indent=2))
if __name__=='__main__':main()
