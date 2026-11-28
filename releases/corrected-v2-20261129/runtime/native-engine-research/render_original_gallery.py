"""Exercise original MovieClip variants and publish only actual GPU readbacks."""
import argparse
import hashlib
import html
import json
import struct
from pathlib import Path
from PIL import Image
from android_native_bridge import AndroidNativeRuntime
from engine_runtime import OUT
from probe_original_movieclip import DRAW
from read_original_texture import SCRIPT


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pid', type=int)
    args = p.parse_args()
    runtime = AndroidNativeRuntime(args.pid)
    draw = runtime.session.create_script(DRAW)
    reader = runtime.session.create_script(SCRIPT)
    draw.load()
    reader.load()
    swf = runtime.alloc(0x240)
    runtime.call(0x1108310, swf)
    resource = runtime.string('sc/chr_barbarian.sc')
    if not (runtime.call(0x1105920, swf, resource, 0, resource, 0, resource, 1) & 255):
        raise RuntimeError('Original SC6 loader rejected barbarian resource')
    runtime.call(0x10f6960, 0)
    output = OUT / 'render-assets/original-gallery'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for level in (1, 5, 13):
        for action in ('idle1', 'run', 'attack1'):
            # Representative coverage, not the full Cartesian product.
            for direction in ({'idle1': 1, 'run': 2, 'attack1': 3}[action],):
                export = f'barbarian{level}_{action}_{direction}'
                clip = runtime.call(0x1109640, swf, runtime.put(export.encode() + b'\0'), 0)
                if not clip:
                    raise RuntimeError(f'Original export missing: {export}')
                count = struct.unpack('<h', runtime.mem_read(clip + 0xbe, 2))[0]
                if count <= 0:
                    raise RuntimeError(f'Invalid native frame count for {export}: {count}')
                for frame, animation_frame in enumerate((0, min(3, count - 1))):
                    # Original goto-frame function also rebuilds child state.
                    # Explicit frames validate rendering, not playback timing.
                    runtime.call(0x10d9720, clip, animation_frame)
                    delta = 0.0
                    result = draw.exports_sync.draw(hex(clip), delta)
                    if result.get('error'):
                        raise RuntimeError(result)
                    readback = reader.exports_sync.readback(result['texture_shared'])
                    if readback.get('error'):
                        raise RuntimeError(readback)
                    raw = reader.exports_sync.pixels()
                    alpha = sum(raw[i] != 0 for i in range(3, len(raw), 4))
                    if not alpha:
                        raise RuntimeError(f'Transparent output: {export} frame {frame}')
                    name = f'{export}-{frame}.png'
                    Image.frombytes('RGBA', (512, 512), raw).transpose(
                        Image.Transpose.FLIP_TOP_BOTTOM).save(output / name)
                    records.append({'export': export, 'frame': frame, 'animation_frame': animation_frame,
                                    'native_frame_count': count, 'delta_input': delta,
                                    'file': name, 'nonzero_alpha_pixels': alpha,
                                    'rgba_sha256': hashlib.sha256(raw).hexdigest(),
                                    'png_sha256': hashlib.sha256((output / name).read_bytes()).hexdigest()})
                    (output / 'partial-frames.json').write_text(json.dumps(records, indent=2))
                print(export, 'captured', flush=True)
    pairs = sum(records[i]['rgba_sha256'] != records[i+1]['rgba_sha256']
                for i in range(0, len(records), 2))
    report = {'pid': args.pid, 'original_gpu_readbacks': len(records),
              'changed_pairs': pairs, 'pairs': len(records)//2,
              'source': 'unchanged international 18.647.5 libg, SC6/SCTX and APK shaders',
              'scene_inputs': {'matrix': [4, 0, 0, 4, 256, 256], 'color': 'ffffffff00000000'},
              'image_conversion': 'RGBA to PNG and vertical row reversal only',
              'animation_sampling': 'original goto-frame 0x10d9720: frame 0 and min(3,count-1); playback timing unverified',
              'full_client_pixel_equivalence_verified': False, 'frames': records}
    (output / 'manifest.json').write_text(json.dumps(report, indent=2))
    cards = ''.join(f'<figure><img src="{r["file"]}"><figcaption>{html.escape(r["export"])} · {r["frame"]}</figcaption></figure>' for r in records)
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>原版 MovieClip GPU 读回</title>
<style>body{font:16px system-ui;background:#17212c;color:#eee;margin:32px}main{display:flex;flex-wrap:wrap}figure{margin:8px;padding:12px;background:#263645}img{width:256px;height:256px;background:repeating-conic-gradient(#53616f 0% 25%,#45535f 0% 50%) 0/20px 20px}figcaption{font-size:12px}</style>
<h1>原版资源与原版绘制函数：GPU 读回</h1><p>等级 1、5、13；待机方向 1、移动方向 2、攻击方向 3；通过原版跳帧函数采样第 0、3 帧（不足 4 帧则取末帧）。这是代表性组合，尚未验证动画播放时序、所有组合、完整客户端像素一致性，也尚未接入完整战场。</p><main>''' + cards + '</main>')
    print(json.dumps({k: v for k, v in report.items() if k != 'frames'}, indent=2))


if __name__ == '__main__':
    main()
