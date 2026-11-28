"""Register unchanged APK shader containers using libg's whole file loader.

11e0490 is called by 136cf00 in the original context startup. Its return
value is void; successful registration is checked later by actual GPU output.
"""
import argparse
import hashlib
import json
import subprocess
import zipfile
from android_native_bridge import AndroidNativeRuntime
from engine_runtime import OUT, ROOT


def register(runtime):
    context = runtime.read64(runtime.base + 0x195f360)
    library = runtime.read64(context + 0x98)
    if not library:
        raise RuntimeError('Original shader library is unavailable')
    assets = ROOT / 'android-runtime/reference-assets'
    entries = []
    with zipfile.ZipFile(ROOT / 'apk-samples/international-18.647.5.apk') as apk:
        for name in sorted(apk.namelist()):
            if not name.startswith('assets/shaders/') or not name.endswith('.shader'):
                continue
            raw = apk.read(name)
            path = assets / name.removeprefix('assets/')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            entries.append({'path': name.removeprefix('assets/'),
                            'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
    subprocess.run([str(ROOT / 'android-runtime/sdk/platform-tools/adb'),
                    '-s', 'emulator-5580', 'push', str(assets / 'shaders'),
                    '/data/local/tmp/coc-native/assets/'], check=True, capture_output=True)
    for entry in entries:
        runtime.call(0x11e0490, library, runtime.put(entry['path'].encode() + b'\0'))
    report = {'pid': runtime.info['process'], 'loader': 'libg+0x11e0490',
              'original_caller': 'libg+0x136cf00', 'files': entries,
              'loader_return_type': 'void', 'pixel_validation_required': True}
    (OUT / 'android-shader-registration.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pid', type=int)
    args = parser.parse_args()
    result = register(AndroidNativeRuntime(args.pid))
    print(f"Registered {len(result['files'])} original shader containers")
