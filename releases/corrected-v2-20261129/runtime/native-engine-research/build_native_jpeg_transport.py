"""Build/deploy a transport-only codec; never modifies the pinned game library."""
import hashlib
import json
import subprocess
from engine_runtime import ROOT

source = ROOT / 'native-engine-research/native_jpeg_transport.c'
output = ROOT / 'android-runtime/libcoc_jpeg_transport_v4.so'
clang = ROOT / 'android-runtime/ndk/android-ndk-r26d/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android26-clang'
subprocess.run([str(clang), '-shared', '-fPIC', '-O3', '-I', str(ROOT / 'android-runtime/jpeg-headers'),
                str(source), '-o', str(output), '-ldl'], check=True)
subprocess.run([str(ROOT / 'android-runtime/sdk/platform-tools/adb'), '-s', 'emulator-5580',
                'push', str(output), '/data/local/tmp/coc-native/'], check=True)
(ROOT / 'android-runtime/native-jpeg-transport-build.json').write_text(json.dumps({
    'scope': 'JPEG transport only, unchanged game engine and GPU pixels',
    'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'binary_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))
