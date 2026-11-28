"""Resolve and retain original packed particle assets for this battle process.

The legacy SC ResourceManager cache is distinct from the packed runtime-asset
cache used at libg+0x7e5fe8. Use that exact whole resolver, keeping its returned
shared owners alive until the owned Android process is terminated. No particle,
logic object, native tick, or replacement image is created here.
"""
import struct
import time

FIND = r'''
rpc.exports={find(address,wanted){
 const table=ptr(address),array=table.add(8).readPointer(),count=table.add(0x14).readU32();
 if(count>20000)throw Error('Invalid native particle table size');
 const names=new Set(wanted),result=[];
 for(let i=0;i<count;i++){
  const data=array.add(i*8).readPointer();if(data.isNull())continue;
  const s=data.add(8),n=s.add(4).readS32();
  if(n<0||n>500)throw Error('Invalid native emitter name');
  const name=(n>=8?s.add(8).readPointer():s.add(8)).readUtf8String(n);
  if(names.has(name)){
   result.push({name,pointer:data.toString(),id:data.add(0x18).readS32()});
   names.delete(name);if(!names.size)break;
  }
 }
 if(names.size)throw Error('Native particle emitters not found: '+[...names].join(','));
 return result;
}};
'''


# These packed wizard-impact assets lose their weak cache entry between
# impacts. Resolving them synchronously again stalls the visual tick by ~120ms.
# Retain original shared owners, as for deployment assets, before combat starts.
BATTLE_PARTICLE_ASSETS = ('Deploy', 'e_chr_WizardAttack_Sparks',
                          'e_chr_WizardAttack_Sparks_lvl2',
                          'e_chr_WizardAttack_Sparks_lvl3')


def prepare_particle_assets(runtime, names=BATTLE_PARTICLE_ASSETS):
    r = runtime
    manager = r.call(0x1134260)
    table = r.call(0xe8a490, r.read64(manager + 8), 9)
    if not table:
        raise RuntimeError('Original ParticleEmitters table unavailable')
    finder = r.session.create_script(FIND)
    finder.load()
    try:
        emitters = finder.exports_sync.find(hex(table), list(names))
    finally:
        finder.unload()
    slots, records = [], []
    for emitter in emitters:
        data = int(emitter['pointer'], 16)
        count = struct.unpack('<i', r.mem_read(data + 0x7c, 4))[0]
        if not 0 < count <= 100:
            raise RuntimeError(('Invalid native emitter asset count', emitter, count))
        assets = r.read64(data + 0x70)
        for index in range(count):
            slot = r.alloc(16)
            started = time.perf_counter()
            # Exact complete resolver called by the original particle spawn path.
            r.call(0x7781b0, slot, assets + 16 * index)
            if not r.read64(slot) or not r.read64(slot + 8):
                raise RuntimeError(('Original particle asset resolution failed', emitter, index))
            slots.append(slot)
            records.append({'emitter': emitter['name'], 'data_id': emitter['id'],
                            'asset': index, 'shared_slot': hex(slot),
                            'seconds': time.perf_counter() - started})
    return slots, {'resolver': '0x7781b0', 'original_caller': '0x7e5fe8',
                   'ownership': 'original shared owners retained until owned process termination',
                   'assets': records}
