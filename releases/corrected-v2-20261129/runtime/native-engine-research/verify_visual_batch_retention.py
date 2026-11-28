"""Large visual API advances equal small batches and retain every native tick."""
import hashlib,json
from engine_runtime import ROOT
from verify_all_townhalls_native import api

def run():
 s=api('scenario')['scenario']
 opts=api('configuration/check',{'scenario':s})['full_configuration']
 s=api('configuration/edit',{'scenario':s,'operation':{'op':'full_configuration','townhall':18,'selection':{
  'army':[{'data':4000000,'count':20}],'spells':[{'data':26000000,'count':1}],
  'guardian':107000000,'defender_reinforcements':[{'id':4000001,'cnt':20}]}}})['scenario']
 actions=[{'kind':'troop','data':4000000,'x':1,'y':4},
          {'kind':'hero','data':28000000,'x':1,'y':20},
          {'kind':'spell','data':26000000,'x':12,'y':12}]
 results=[]
 for batches in ([240],[16]*15):
  api('create',{'scenario':s,'view_only':True})
  v=api('advance',{'steps':4,'actions':actions,'view_only':True});assert all(c['result']==0 for c in v['commands'])
  for n in batches:
   v=api('advance',{'steps':n,'view_only':True});assert not v['error']
  frames=api('export')['frames'];assert [f['step'] for f in frames]==list(range(245))
  results.append(frames)
 assert results[0]==results[1],'Native observations differ with API batch size'
 out={'passed':True,'townhall':18,'compared_api_batches':[[4,240],[4]+[16]*15],'retained_frames_per_run':245,
      'all_observations_equal':True,'native_frame_sha256':hashlib.sha256(json.dumps(results[0],sort_keys=True).encode()).hexdigest()}
 (ROOT/'android-runtime/visual-batch-retention-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run()
