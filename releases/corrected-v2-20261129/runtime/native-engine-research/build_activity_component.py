"""Build a separate Activity APK; does not overwrite the resident host or original APK."""
import os
from pathlib import Path
import subprocess
import zipfile
from engine_runtime import ROOT


def main():
    out = ROOT / 'android-runtime/activity-host'
    classes = out / 'classes'
    classes.mkdir(parents=True, exist_ok=True)
    jbr = Path('/home/kemove/.cache/JetBrains/RemoteDev/dist/6be7d8bc400d7_pycharm-professional-243.23654.74/jbr/bin')
    stub = ROOT / 'android-runtime/android-api-stubs.jar'
    sources = [ROOT / 'native-engine-research/OfflineBattleHost.java',
               ROOT / 'native-engine-research/activity-host/OfflineBattleActivity.java']
    adapter_dir = out / 'source/com/supercell/titan'
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter = adapter_dir / 'ApplicationUtilBase.java'
    source = (ROOT / 'native-engine-research/offline-platform/com/supercell/titan/ApplicationUtilBase.java').read_text()
    source = source.replace('"/data/local/tmp/coc-native/component-preferences.properties"',
                            'new java.io.File(((android.content.Context)systemContext()).getFilesDir(), "component-preferences.properties").getPath()')
    adapter.write_text(source)
    sources.append(adapter)
    subprocess.run([str(jbr/'javac'), '--release', '8', '-cp', str(stub), '-d', str(classes), *map(str,sources)],check=True)
    subprocess.run([str(jbr/'java'), '-cp', str(ROOT/'android-runtime/r8-8.3.37.jar'),
                    'com.android.tools.r8.D8', '--min-api', '26', '--lib', str(stub),
                    '--output', str(out), *map(str,sorted(classes.rglob('*.class')))],check=True)
    clang = ROOT/'android-runtime/ndk/android-ndk-r26d/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android26-clang'
    library = out/'liboffline_art_host.so'
    subprocess.run([str(clang),'-shared','-fPIC','-O2',str(ROOT/'native-engine-research/android_art_render_host.c'),
                    '-o',str(library),'-ldl','-lmediandk','-landroid'],check=True)
    toolroot=ROOT/'android-runtime/apk-host-tools/root/usr'
    env=dict(os.environ,LD_LIBRARY_PATH=str(toolroot/'lib/x86_64-linux-gnu/android')+':'+str(toolroot/'lib/x86_64-linux-gnu')+':'+str(toolroot/'lib/p7zip'))
    unsigned=out/'unsigned.apk'
    subprocess.run([str(toolroot/'bin/aapt'),'package','-f','-M',str(ROOT/'native-engine-research/activity-host/AndroidManifest.xml'),
                    '-I',str(stub),'-F',str(unsigned)],env=env,check=True)
    with zipfile.ZipFile(unsigned,'a',compression=zipfile.ZIP_DEFLATED) as target:
        target.write(out/'classes.dex','classes.dex')
        target.write(library,'lib/x86_64/liboffline_art_host.so')
        for name in ('libg.so','libscid_sdk.so','libfmod.so','libsentry-android.so','libsentry.so','libc++_shared.so','libQuagoTool.so'):
            target.write(ROOT/'apk-samples/extracted/international-18.647.5/lib/x86_64'/name,'lib/x86_64/'+name)
        with zipfile.ZipFile(ROOT/'apk-samples/international-18.647.5.apk') as original:
            for index,name in enumerate(['classes.dex','classes2.dex','classes3.dex'],2):
                target.writestr(f'classes{index}.dex',original.read(name))
    key=out/'research-only.p12'
    if not key.exists():
        subprocess.run([str(jbr/'keytool'),'-genkeypair','-keystore',str(key),'-storepass','offline-research',
                        '-keypass','offline-research','-alias','research','-dname','CN=Offline Research',
                        '-keyalg','RSA','-validity','3650'],check=True)
    signer=ROOT/'apk-samples/verification-tools/usr/share/java/apksigner-31.0.2.jar'
    signed=out/'offline-activity-host.apk'
    subprocess.run([str(jbr/'java'),'-jar',str(signer),'sign','--ks',str(key),'--ks-pass','pass:offline-research',
                    '--out',str(signed),str(unsigned)],check=True)
    print(signed)


if __name__=='__main__':main()
