"""Read-only pinned loader/serializer string references from a live component."""
import bisect,json,re,struct,urllib.request
from capstone import Cs,CS_ARCH_X86,CS_MODE_64
from android_art_bridge import ArtNativeRuntime
from engine_runtime import OUT,ROOT

def run():
 d=(OUT/'libg-init-memory.bin').read_bytes();hdr=0x353508;n=struct.unpack_from('<I',d,hdr+8)[0]
 starts=[hdr+struct.unpack_from('<i',d,hdr+12+i*8)[0] for i in range(n)]
 cs=Cs(CS_ARCH_X86,CS_MODE_64);cs.skipdata=True;refs=[]
 for lo,hi in [(0xf00000,0xf90000),(0xd6a000,0xd70000)]:
  for ins in cs.disasm(d[lo:hi],lo):
   if ins.mnemonic!='lea':continue
   m=re.search(r'rip ([+-]) (0x[0-9a-f]+)',ins.op_str)
   if m:
    offset=ins.address+ins.size+int(m[2],16)*(1 if m[1]=='+' else -1)
    if 0<offset<len(d):refs.append({'instruction':hex(ins.address),'function':hex(starts[bisect.bisect_right(starts,ins.address)-1]),'offset':offset})
 state=json.load(urllib.request.urlopen('http://127.0.0.1:8766/api/view-state'));r=ArtNativeRuntime(state['pid'])
 script=r.session.create_script("""const b=Process.getModuleByName('libg.so').base;rpc.exports={read(refs){return refs.flatMap(ref=>{try{const p=b.add(ref.offset),n=p.add(4).readU32();if(n<2||n>80)return [];const text=(n>=8?p.add(8).readPointer():p.add(8)).readUtf8String(n);if(!/^[a-z0-9_]+$/.test(text))return [];return [{...ref,text}];}catch(e){return []}})}};""")
 script.load();rows=script.exports_sync.read(refs);script.unload();
 for ref in refs:
  off=ref['offset']
  try:text=d[off:d.index(0,off,off+65)].decode('ascii')
  except Exception:continue
  if re.fullmatch('[a-z][a-z0-9_]{0,50}',text):rows.append({**ref,'text':text,'literal':True})
 r.session.detach()
 (ROOT/'android-runtime/full-profile-schema-references.json').write_text(json.dumps(rows,indent=2)+'\n')
 for row in rows:
  if any(s in row['text'] for s in ['weapon','mini','weap','upgw','pet','siege','merge','spell']):print(row)
if __name__=='__main__':run()
