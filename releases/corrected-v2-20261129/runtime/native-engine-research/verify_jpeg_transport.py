"""Compare transport JPEG with original GPU RGBA while the browser is paused."""
import io,json,hashlib,urllib.request
from PIL import Image,ImageChops,ImageStat
from android_art_bridge import ArtNativeRuntime
from render_original_scene import SceneRenderer
from engine_runtime import ROOT,OUT
with urllib.request.urlopen('http://127.0.0.1:8766/api/state') as response:
 state=json.load(response)
init=json.loads((OUT/'native-scene-session.json').read_text())
assert init['pid']==state['pid']
r=ArtNativeRuntime(state['pid'])
try:
 renderer=SceneRenderer(r,int(init['events'][-1]['pointer'],16))
 raw=renderer.pixels();jpeg=bytes(renderer.jpeg())
 original=Image.frombytes('RGBA',(1280,720),raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM).convert('RGB')
 encoded=Image.open(io.BytesIO(jpeg)).convert('RGB')
 assert encoded.size==original.size
 mae=sum(ImageStat.Stat(ImageChops.difference(original,encoded)).mean)/3
 assert mae<8,mae
 result={'original_gpu_rgba_sha256':hashlib.sha256(raw).hexdigest(),'jpeg_bytes':len(jpeg),'dimensions':list(encoded.size),'mean_absolute_rgb_error':mae,'quality':80,'passed':True,'scope':'transport compression and orientation; not comparison to a complete official client'}
 (ROOT/'android-runtime/jpeg-transport-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
finally:r.session.detach()
