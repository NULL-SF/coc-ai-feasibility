"""Compile OS host components from shipped source; never overwrites or deploys engine files."""
from pathlib import Path
import argparse,os,shutil,subprocess,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets-root',type=Path,default=ROOT/'simulator-assets');p.add_argument('--output',type=Path,required=True);p.add_argument('--java-home',type=Path);a=p.parse_args();assets=a.assets_root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 src=ROOT/'simulator/src';android=assets/'android-runtime';clang=android/'ndk/android-ndk-r26d/toolchains/llvm/prebuilt/linux-x86_64/bin/x86_64-linux-android26-clang'
 home=a.java_home or (Path(os.environ['JAVA_HOME']) if os.environ.get('JAVA_HOME') else None)
 def java_tool(name):
  tool=str(home/'bin'/name) if home else shutil.which(name)
  if not tool or not Path(tool).is_file():raise RuntimeError('Install a JDK with javac/java or pass --java-home: '+name)
  return tool
 javac,java=java_tool('javac'),java_tool('java');stub=android/'android-api-stubs.jar';r8=android/'r8-8.3.37.jar'
 for path in (clang,stub,r8):assert path.is_file(),str(path)
 commands=[]
 def run(args):commands.append(list(map(str,args)));subprocess.run(list(map(str,args)),check=True)
 for source,target in [('android_native_host.c','android_native_host'),('host_bionic_component.c','host_component'),('host_bionic_gadget.c','gadget_component')]:run([clang,'-D_GNU_SOURCE','-fPIE','-pie','-O2',src/source,'-o',out/target,'-ldl'])
 run([clang,'-D_GNU_SOURCE','-fPIE','-pie','-O2',src/'android_render_host.c','-o',out/'android_render_host','-ldl','-lmediandk','-landroid'])
 run([clang,'-shared','-fPIC','-O2',src/'android_art_render_host.c','-o',out/'liboffline_art_host.so','-ldl','-lmediandk','-landroid'])
 classes=out/'classes';classes.mkdir();sources=[src/'OfflineBattleHost.java',*sorted((src/'offline-platform').rglob('*.java'))]
 run([javac,'--release','8','-Xlint:-options','-cp',stub,'-d',classes,*sources]);dex=out/'dex';dex.mkdir()
 run([java,'-cp',r8,'com.android.tools.r8.D8','--min-api','26','--output',dex,*sorted(classes.rglob('*.class'))])
 artifacts={str(q.relative_to(out)):{'bytes':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in out.rglob('*') if q.is_file()}
 assert (dex/'classes.dex').read_bytes().startswith(b'dex\n')
 for name in ('android_native_host','host_component','gadget_component','android_render_host','liboffline_art_host.so'):assert (out/name).read_bytes().startswith(b'\x7fELF')
 result={'passed':True,'compiled_artifacts':artifacts,'commands':commands,'sources':{str(q.relative_to(src)):hashlib.sha256(q.read_bytes()).hexdigest() for q in src.rglob('*') if q.is_file()},'game_library_recompiled':False,'deployed':False}
 (out/'build-manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed':True,'artifacts':list(artifacts),'deployed':False}))
if __name__=='__main__':main()
