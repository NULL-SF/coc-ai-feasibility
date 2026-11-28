"""Build the OS-only ART host and explicit component platform adapter."""
from pathlib import Path
import subprocess
from engine_runtime import ROOT


def main():
    jbr = Path('/home/kemove/.cache/JetBrains/RemoteDev/dist/6be7d8bc400d7_pycharm-professional-243.23654.74/jbr/bin')
    out = ROOT / 'android-runtime/art-host'
    out.mkdir(exist_ok=True)
    sources = [ROOT / 'native-engine-research/OfflineBattleHost.java',
               *sorted((ROOT / 'native-engine-research/offline-platform').rglob('*.java'))]
    subprocess.run([str(jbr / 'javac'), '--release', '8', '-Xlint:-options', '-cp',
                    str(ROOT / 'android-runtime/android-api-stubs.jar'), '-d', str(out), *map(str, sources)], check=True)
    classes = sorted(out.rglob('*.class'))
    subprocess.run([str(jbr / 'java'), '-cp', str(ROOT / 'android-runtime/r8-8.3.37.jar'),
                    'com.android.tools.r8.D8', '--min-api', '26', '--output', str(out), *map(str, classes)], check=True)
    clang = ROOT / 'android-runtime/ndk/android-ndk-r26d/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android26-clang'
    subprocess.run([str(clang), '-shared', '-fPIC', '-O2',
                    str(ROOT / 'native-engine-research/android_art_render_host.c'),
                    '-o', str(ROOT / 'android-runtime/liboffline_art_host.so'), '-ldl', '-lmediandk', '-landroid'], check=True)
    adb = [str(ROOT / 'android-runtime/sdk/platform-tools/adb'), '-s', 'emulator-5580']
    # Existing components may still mmap these files. Replace their directory
    # entries atomically instead of truncating an inode used by a live process.
    for path in (ROOT / 'android-runtime/liboffline_art_host.so', out / 'classes.dex'):
        remote = '/data/local/tmp/coc-native/' + path.name
        subprocess.run(adb + ['push', str(path), remote + '.next'], check=True)
        subprocess.run(adb + ['shell', 'mv', remote + '.next', remote], check=True)


if __name__ == '__main__':
    main()
