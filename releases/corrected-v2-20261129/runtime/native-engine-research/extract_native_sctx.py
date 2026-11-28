"""Extract ASTC blocks using the original SCTX reader and embedded Zstandard.

No texture pixels are invented. This is resource extraction, not a renderer.
"""
import ctypes
import ctypes.util
import hashlib
import json
import struct
import zipfile
from engine_runtime import EngineRuntime, ROOT, OUT, BASE

# Version-pinned undefined STB_WEAK tracing symbols. With no tracing provider,
# the Android ELF loader resolves these optional addresses to NULL, rather than
# to the harness's generic non-null import trampolines. No function is patched.
WEAK_TRACE_GOT=(0x189b1b0,0x189be78,0x189b1b8,0x189be80,
                0x189b1c0,0x189be88,0x189b1c8,0x189be90)


def field(raw, table, index, kind, default=0):
    vtable=table-struct.unpack_from('<i',raw,table)[0]
    if 4+index*2+2>struct.unpack_from('<H',raw,vtable)[0]:return default
    offset=struct.unpack_from('<H',raw,vtable+4+index*2)[0]
    return struct.unpack_from(kind,raw,table+offset)[0] if offset else default


def main():
    r=EngineRuntime()
    for address in WEAK_TRACE_GOT:r.write64(BASE+address,0)
    path='assets/sc/chr_barbarian_0.sctx'
    with zipfile.ZipFile(ROOT/'apk-samples/international-18.647.5.apk') as apk:raw=apk.read(path)
    pointer=r.put(raw)
    assert r.call(0x11f0220,pointer,len(raw))&255
    assert r.call(0x11f0250,pointer)&255
    obj=r.alloc(0xa8);r.call(0x11f0450,obj,pointer,len(raw))
    table=r.read64(obj+0x88)-pointer
    fmt=field(raw,table,1,'<I');width=field(raw,table,2,'<H');height=field(raw,table,3,'<H')
    flags=field(raw,table,6,'<I');decoded_size=field(raw,table,7,'<I')
    format_name=r.cstring(r.call(0x11dd1e0,fmt)).decode()
    native_size=r.call(0x11ef4a0,fmt,width,height,1)
    assert format_name=='ASTC_6x6_LDR' and flags&1 and native_size==decoded_size
    metadata_size=struct.unpack_from('<I',raw)[0]
    mip_metadata_size=struct.unpack_from('<I',raw,metadata_size+4)[0]
    payload=metadata_size+8+mip_metadata_size
    decoder=r.read64(obj+0xa0);context=r.read64(decoder+0x38)
    target=r.alloc(decoded_size)
    output=r.put(struct.pack('<QQQ',target,decoded_size,0))
    input_buffer=r.put(struct.pack('<QQQ',pointer+payload,len(raw)-payload,0))
    result=r.call(0x17b6260,context,output,input_buffer,instructions=1_000_000_000,seconds=40)
    assert result==0 and r.read64(output+16)==decoded_size and r.read64(input_buffer+16)==len(raw)-payload
    blocks=bytes(r.uc.mem_read(target,decoded_size))
    # Independent standard codec comparison validates only lossless Zstd output.
    zstd=ctypes.CDLL(ctypes.util.find_library('zstd'))
    zstd.ZSTD_decompress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
    zstd.ZSTD_decompress.restype=ctypes.c_size_t
    host_output=ctypes.create_string_buffer(decoded_size);compressed=ctypes.create_string_buffer(raw[payload:])
    count=zstd.ZSTD_decompress(host_output,decoded_size,compressed,len(raw)-payload)
    assert count==decoded_size and host_output.raw==blocks
    destination=OUT/'render-assets';destination.mkdir(exist_ok=True)
    astc_header=bytes.fromhex('13aba15c')+bytes([6,6,1])+width.to_bytes(3,'little')+height.to_bytes(3,'little')+(1).to_bytes(3,'little')
    (destination/'chr_barbarian_0.astc').write_bytes(astc_header+blocks)
    report={'input':path,'input_sha256':hashlib.sha256(raw).hexdigest(),'native_format':format_name,'format_id':fmt,
            'width':width,'height':height,'decoded_bytes':len(blocks),'payload_offset':payload,
            'blocks_sha256':hashlib.sha256(blocks).hexdigest(),'original_embedded_zstd_executed':True,
            'host_standard_zstd_output_identical':True,'optional_weak_trace_provider':'absent; pointers resolved to NULL',
            'output':'render-assets/chr_barbarian_0.astc','pixel_decoding_complete':False,'official_rendering_complete':False}
    (OUT/'native-texture-extraction.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
