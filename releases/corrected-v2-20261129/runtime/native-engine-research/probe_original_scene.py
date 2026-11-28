"""Initialize the original application/scene constructors, recording failures.

The Java auxiliary class is an explicit component OS adapter, not an official
client oracle. Native application, scene and object code are never replaced.
"""
import argparse
import json
import sys
import time
from android_art_bridge import ArtNativeRuntime
from engine_runtime import ROOT, OUT


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pid', type=int)
    p.add_argument('--window', required=True)
    args = p.parse_args()
    r = ArtNativeRuntime(args.pid)
    report = {'pid': args.pid, 'module': r.info, 'stage': 'attached',
              'platform': 'real Android/Bionic/ART; explicit component ApplicationUtilBase OS adapter',
              'original_client_equivalence_verified': False}
    def save():
        (OUT / 'original-scene-initialization.json').write_text(json.dumps(report, indent=2))
    try:
        start = r.read64(r.base + 0x195ce60)
        delay = max(0, 17 - (int(time.time()) - start))
        if delay:
            print('Waiting for original RNG clock condition', delay, flush=True)
            time.sleep(delay)
        app = r.call(0x63eed0)
        report['application'] = hex(app)
        report['stage'] = 'original_application_constructed'
        save()
        print(report['stage'], hex(app), flush=True)
        import initialize_android_engine
        initialize_android_engine.AndroidNativeRuntime = ArtNativeRuntime
        original_argv = sys.argv
        try:
            sys.argv = ['initialize_android_engine.py', str(args.pid), '--output',
                        str(ROOT / 'android-runtime/art-engine-initialization.json')]
            initialize_android_engine.main()
        finally:
            sys.argv = original_argv
        state = json.loads((ROOT / 'android-runtime/art-engine-initialization.json').read_text())
        if state['stage'] != 'ready':
            raise RuntimeError(state['error'])
        # Original GLES factory uses the owned Android window as input.
        target = r.alloc(16)
        params = r.alloc(0x80)
        r.mem_write(params, (24).to_bytes(4, 'little') + (8).to_bytes(4, 'little'))
        r.mem_write(params + 0x10, b'\x02')
        r.call(0x11ca5b0, target, params, int(args.window, 16))
        from register_original_shaders import register
        register(r)
        r.call(0x10f6960, 0)
        report['stage'] = 'original_resources_and_gles_ready'
        save()
        game = r.alloc(0x338)
        r.call(0xbf0390, game)
        report['visual_gamemode'] = hex(game)
        report['native_logic_mode'] = hex(r.read64(game + 0x160))
        report['stage'] = 'original_visual_gamemode_constructed'
        print(report['stage'], hex(game), flush=True)
    except Exception as exc:
        report['error'] = str(exc)
        print('Scene initialization error:', exc, flush=True)
    save()


if __name__ == '__main__':
    main()
