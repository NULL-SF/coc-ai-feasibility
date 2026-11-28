"""First original-code SCTX parsing probe; does NOT decode pixels or render."""
import hashlib
import json
import zipfile
from engine_runtime import EngineRuntime, ROOT, OUT


def main():
    runtime=EngineRuntime()
    with zipfile.ZipFile(ROOT/'apk-samples/international-18.647.5.apk') as apk:
        textures=[x for x in apk.infolist() if x.filename.startswith('assets/') and x.filename.endswith('.sctx')]
        buffer=runtime.alloc(max(x.file_size for x in textures))
        records=[]
        for entry in textures:
            raw=apk.read(entry.filename);runtime.uc.mem_write(buffer,raw)
            record={'path':entry.filename,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
                    'native_signature':bool(runtime.call(0x11f0220,buffer,len(raw)) & 0xff),
                    'native_metadata_structure_valid':bool(runtime.call(0x11f0250,buffer) & 0xff)}
            if entry.filename in ('assets/sc/chr_barbarian_0.sctx','assets/sc/buildings_0.sctx'):
                obj=runtime.alloc(0xa8)
                runtime.call(0x11f0450,obj,buffer,len(raw))
                record['native_texture_constructor_returned']=True
                record['metadata_pointer_nonnull']=bool(runtime.read64(obj+0x88))
            records.append(record)
        negative=bytearray(apk.read('assets/sc/chr_barbarian_0.sctx'));negative[8]^=1
        runtime.uc.mem_write(buffer,bytes(negative))
        rejected=not bool(runtime.call(0x11f0220,buffer,len(negative)) & 0xff)
    report={'scope':'Original texture signature/metadata verifier and selected original constructors; not pixel decoding or rendering',
            'entry_offsets':{'signature':'0x11f0220','metadata_verifier':'0x11f0250','texture_constructor':'0x11f0450','asset_registration':'0x11843c0'},
            'textures':records,'count':len(records),'all_signature_and_metadata_valid':all(r['native_signature'] and r['native_metadata_structure_valid'] for r in records),
            'mutated_signature_rejected':rejected,'pixels_decoded':False,'official_draw_calls_executed':False,
            'remaining':['Recover texture compression and mip-level pixel extraction','Decode SC6 clip/shape/animation schema and export references',
                         'Resolve battle object state to actual clip/animation/direction/frame','Execute original rendering backend or separately validate a renderer against original captures']}
    (OUT/'render-resource-probe.json').write_text(json.dumps(report,indent=2))
    print({k:report[k] for k in ('count','all_signature_and_metadata_valid','mutated_signature_rejected','pixels_decoded','official_draw_calls_executed')})

if __name__=='__main__':main()
