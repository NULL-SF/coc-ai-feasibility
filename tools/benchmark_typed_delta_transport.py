import sys,pickle,time,json,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from training.typed_entity_tensorizer import NumericNode,pack_nodes
B=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');obs=pickle.load((B/'typed-memory-comparison-20261121-final/real-observations.pkl').open('rb'));sent=set();received={};fullbytes=deltabytes=0;encode=decode=0.
for o in obs:
 p=o['typed_entities'];new=[]
 def send(n):
  if n.digest in sent:return
  for c in n.children:send(c)
  new.append((n.type_index,n.kind,n.role,n.blob,n.arrays.unpack(),tuple(c.digest for c in n.children),n.digest));sent.add(n.digest)
 for key in ['entities','resources','operations']:
  for n in p[key]:send(n)
 send(p['context'])
 roots={key:tuple(n.digest for n in p[key]) for key in ['entities','resources','operations']};roots['context']=p['context'].digest
 start=time.perf_counter();wire=pickle.dumps((new,roots),protocol=5);encode+=time.perf_counter()-start;deltabytes+=len(wire);fullbytes+=len(pickle.dumps(p,protocol=5))
 start=time.perf_counter();incoming,rootids=pickle.loads(wire)
 for t,k,r,blob,arrays,children,digest in incoming:received[digest]=NumericNode(t,k,r,blob,arrays,tuple(received[d] for d in children),digest)
 restored={key:[received[d] for d in rootids[key]] for key in ['entities','resources','operations']};restored['context']=received[rootids['context']];decode+=time.perf_counter()-start
 # Same ordered tensorization, including repeated root slots and child edges.
 before=pack_nodes(p['entities']+p['operations']+[p['context']]);after=pack_nodes(restored['entities']+restored['operations']+[restored['context']])
 for key in before:
  if key=='schedule':
   for aa,bb in zip(before[key],after[key]):
    for a,b in zip(aa,bb):np.testing.assert_array_equal(a,b)
  else:np.testing.assert_array_equal(before[key],after[key])
x={'frames':len(obs),'full_typed_payload_bytes':fullbytes,'delta_typed_payload_bytes':deltabytes,'reduction':1-deltabytes/fullbytes,'delta_pickle_encode_seconds':encode,'delta_decode_and_restore_seconds':decode,'tensorizer_arrays_equal':True,'scope':'Standalone episode dictionary prototype, typed payload only; full input packet and training throughput not benchmarked.'}
print(json.dumps(x,indent=2));(B/'typed-memory-comparison-20261121-grouped/delta-transport-prototype.json').write_text(json.dumps(x,indent=2))
