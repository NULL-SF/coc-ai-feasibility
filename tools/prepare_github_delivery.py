"""Export the fixed delivery and curated documentation; never copy runtime assets or runs."""
from pathlib import Path
import argparse,shutil,json,hashlib,os,re,subprocess,time
ROOT=Path(__file__).resolve().parents[1]
IGNORE='''# Local execution/data and original application assets
.venv/
.cache/
__pycache__/
*.py[cod]
.git/
.env
.env.*
!.env.example
/android-runtime/
/artifacts/
/simulator-assets/
/android-runtime
/apk-samples
/apk-samples/
/runs/
/archive/
/datasets/base-layouts/raw/**/source-main.zip
/github-ready/
**/runtime/android-runtime
**/runtime/apk-samples
**/runtime/runs
**/runtime/tests
**/runtime/tools
**/runtime/visualization
**/runtime/datasets
**/runtime/frontend
**/runtime/native-engine-research/international-18.647.5
**/runtime/native-engine-research/libserver
**/runtime/native-engine-research/offline-platform
**/runtime/native-engine-research/activity-host
**/runtime/native-engine-research/diagnostics
**/unified-training-data
# Weights and trajectories are distributed separately, not ordinary Git objects
*.pt
*.pth
*.ckpt
*.apk
*.so
*.mp4
*.log
*.jsonl
*.json.gz
*.tmp
'''
def copy_file(src,dst):
 dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def copy_source_tree(src,dst):
 for base,dirs,files in os.walk(src,followlinks=False):
  dirs[:]=[d for d in dirs if d not in ('__pycache__','.git') and not (Path(base)/d).is_symlink()]
  for name in files:
   p=Path(base)/name
   if p.suffix in ('.pyc','.pyo'):continue
   if p.is_symlink() and (not p.is_file() or p.suffix not in ('.c','.h','.java','.md','.txt','.xml')):continue
   copy_file(p,dst/p.relative_to(src))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'github-ready');a=p.parse_args();out=a.output.resolve()
 if out.exists():raise SystemExit('Output exists; choose another empty --output rather than overwrite review work')
 out.mkdir(parents=True);release=out/'releases/corrected-v2-20261129';original=ROOT/'releases/corrected-v2-20261129'
 copy_source_tree(original,release)
 # No environment-specific symlinks are exported. Code aliases target the frozen source.
 (out/'releases/current').symlink_to('corrected-v2-20261129')
 for name in ('training','coc_battle','native-engine-research'):(out/name).symlink_to('releases/corrected-v2-20261129/runtime/'+name)
 copy_source_tree(ROOT/'docs',out/'docs');copy_source_tree(ROOT/'frontend',out/'frontend')
 for name in ('unified-training.html','unified-training.js'):
  if (ROOT/'visualization'/name).is_file():copy_file(ROOT/'visualization'/name,out/'visualization'/name)
 copy_file(ROOT/'visualization/ai-replays.html',out/'visualization/ai-replays.html')
 replay_index=json.loads((ROOT/'visualization/ai-replays/index.json').read_text())
 for name in ['index.json']+[x['id']+'.json' for x in replay_index['replays']]:copy_file(ROOT/'visualization/ai-replays'/name,out/'visualization/ai-replays'/name)
 (out/'visualization/index.html').symlink_to('../frontend/original.html')
 copy_source_tree(ROOT/'visualization/delivery-monitor',out/'visualization/delivery-monitor')
 # Keep Python support tools and test source; do not traverse their links or generated files.
 for folder in ('tools','tests'):
  for src in (ROOT/folder).rglob('*.py'):
   if '__pycache__' not in src.parts and not src.is_symlink():copy_file(src,out/folder/src.relative_to(ROOT/folder))
 for name in ('requirements-training.txt','requirements-engine.txt','requirements-tools.txt','requirements-restored-lock.txt'):copy_file(ROOT/name,out/name)
 for src in (out/'frontend').iterdir():
  (out/'visualization'/src.name).symlink_to('../frontend/'+src.name)
 for src in (ROOT/'datasets/base-layouts/raw').rglob('*'):
  if src.is_file() and src.name!='source-main.zip':copy_file(src,out/src.relative_to(ROOT))
 for folder in ('datasets/benchmark','simulator'):
  if (ROOT/folder).exists():copy_source_tree(ROOT/folder,out/folder)
 for name in ('README.md','base-layouts/source-files.json'):
  if (ROOT/'datasets'/name).exists():copy_file(ROOT/'datasets'/name,out/'datasets'/name)
 for src in (ROOT/'datasets/base-layouts/curated').rglob('*.json'):
  if src.is_file() and not src.is_symlink():copy_file(src,out/src.relative_to(ROOT))
 for name in ('README.md','download-manifest.json'):
  copy_file(ROOT/'datasets/base-layouts'/name,out/'datasets/base-layouts'/name)
 # Weights stay in this local review folder but are ignored by Git.
 (out/'.gitignore').write_text(IGNORE)
 readme=(ROOT/'README.md').read_text();readme=readme.replace('根目录同名Python模块是研究工作区，不应与冻结交付源码混用。','此待上传仓库的根目录Python包链接到冻结交付源码；原本机研究工作区不在此仓库内。')
 readme=readme.replace('原始资料保留在runs/','原始资料仅在原工作机runs/保留').replace('GitHub待上传目录为`github-ready/`，由`tools/prepare_github_delivery.py`生成。它与全量研究工作区分开，避免上传实验权重、原始聊天、缓存和APK。','此目录已是清理后的GitHub仓库。初始化依赖见 `docs/GITHUB_PREPARATION.md`；权重按 `MODEL_WEIGHTS.md` 单独发布。原工作区的 runs/、APK、缓存和原始聊天不在Git提交中。')
 (out/'README.md').write_text(readme)
 weights=[]
 for name in ('policy.pt','training-final.pt'):
  src=release/'checkpoints'/name;weights.append({'name':name,'bytes':src.stat().st_size,'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'distribution':'Separate GitHub Release attachment; ignored by Git'})
 (out/'MODEL_WEIGHTS.md').write_text('# 模型权重单独发布\n\n源码Git提交不包含.pt。将以下文件作为GitHub Release附件上传；下载后放到`releases/corrected-v2-20261129/checkpoints/`。本地待上传目录已保留这两个文件，且被.gitignore排除。\n\n| 文件 | 字节 | SHA256 |\n|---|---:|---|\n'+'\n'.join(f"| {w['name']} | {w['bytes']} | `{w['sha256']}` |" for w in weights)+'\n')
 (out/'weights-manifest.json').write_text(json.dumps(weights,indent=2)+'\n')
 # The old verification entry reads local research pickles. Use a portable hash/load check here.
 (release/'verify.py').write_text('''from pathlib import Path
import json,hashlib
from policy import load_policy
root=Path(__file__).resolve().parent
manifest=json.loads((root/'release.json').read_text())
checked=0
for name,digest in manifest['sha256'].items():
    p=root/name
    if name.startswith('checkpoints/') and not p.exists():continue
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
    checked+=1
model=load_policy('cpu')
assert sum(p.numel() for p in model.parameters())==2444067
print(json.dumps({'loaded':True,'parameters':2444067,'files_checked':checked,'scope':'Packaged hashes and strict CPU model load; no new training'}))
''')
 (release/'README.md').write_text((release/'README.md').read_text().replace('/home/kemove/coc-ai-feasibility','<PROJECT_ROOT>').replace('`runs/v2-delivery-20261129/` 保存停止实验的记录。','停止实验的精选记录在 `evidence/experiments-stopped.json`。').replace('`runs/current-delivery.json`','`releases/current/release.json`')+'\nGitHub准备包说明：原工作机的外部资源链接未随源码导出。先运行仓库根目录 `python tools/setup_delivery_links.py` 配置本地资源；权重见根目录 `MODEL_WEIGHTS.md`。本目录verify.py为不依赖研究轨迹的可分发校验入口；原52观测检查报告保留在evidence中。\n')
 (release/'train.py').write_text('"""Explicit training entry for the delivered architecture. Never auto-started."""\nfrom pathlib import Path\nimport argparse,os,sys,shlex,json,time\nROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]\np=argparse.ArgumentParser(description=__doc__)\np.add_argument(\'--output\',required=True);p.add_argument(\'--optimizer-steps\',type=int,default=4096)\np.add_argument(\'--seed\',type=int,default=17);p.add_argument(\'--resume\')\np.add_argument(\'--devices\',nargs=\'+\',default=[\'cuda:0\'],help=\'Visible CUDA device names; repeat original layout with cuda:0 cuda:1 cuda:3 cuda:4\')\np.add_argument(\'--workers\',type=int,default=32)\np.add_argument(\'--print-command\',action=\'store_true\');a=p.parse_args()\ncommand=[sys.executable,\'-u\',\'-m\',\'training.unified_run\',\n \'--output\',str(Path(a.output).resolve()),\'--catalog\',str(ROOT/\'catalog.json\'),\n \'--architecture\',\'legacy\',\'--device\',a.devices[0],\'--learner-devices\',*a.devices,\n \'--learner-execution\',\'threads\',\'--learner-microbatches\',*([\'32\']*len(a.devices)),\'--precision\',\'fp32\',\'--tick-unit\',\'1\',\n \'--inference-devices\',a.devices[0],\'--workers\',str(a.workers),\'--inference-batch\',\'32\',\'--inference-wait\',\'.003\',\n \'--replay-window\',\'256\',\'--optimizer-steps\',str(a.optimizer_steps),\'--ppo-epochs\',\'4\',\'--learning-rate\',\'6e-5\',\n \'--backbone-learning-rate\',\'2e-5\',\'--entropy\',\'.003\',\'--target-kl\',\'none\',\'--groups\',\'4\',\'--group-size\',\'8\',\n \'--evaluate-every\',\'32\',\'--evaluation-size\',\'64\',\'--seed\',str(a.seed),\'--threads\',\'1\']\nif a.resume:command+=[\'--resume\',str(Path(a.resume).resolve())]\nif a.print_command:print(\'cd \'+shlex.quote(str(ROOT/\'runtime\'))+\' && PYTHONPATH=\'+shlex.quote(str(ROOT/\'runtime\'))+\' \'+shlex.join(command));sys.exit(0)\npointer=PROJECT/\'runs/current-unified-run.json\';pointer.parent.mkdir(exist_ok=True)\npending=pointer.with_suffix(\'.json.tmp\');pending.write_text(json.dumps(dict(run=str(Path(a.output).resolve()),pid=os.getpid(),started_at=time.time())))\npending.replace(pointer)\nenv=os.environ.copy();env.update(PYTHONPATH=str(ROOT/\'runtime\'),OMP_NUM_THREADS=\'1\',MKL_NUM_THREADS=\'1\',PYTORCH_CUDA_ALLOC_CONF=\'expandable_segments:False\')\nos.chdir(ROOT/\'runtime\');os.execve(command[0],command,env)\n')
 # Normalize only documentation/audit metadata; frozen runtime bytes are never edited.
 replaced=[]
 for folder in (out/'docs',release/'evidence'):
  for src in folder.rglob('*'):
   if src.suffix not in ('.md','.json','.csv'):continue
   s=src.read_text();t=s.replace(str(ROOT),'${PROJECT_ROOT}')
   if s!=t:src.write_text(t);replaced.append(str(src.relative_to(out)))
 m=json.loads((release/'release.json').read_text())
 def normalize(x):
  if isinstance(x,str):return x.replace(str(ROOT),'${PROJECT_ROOT}')
  if isinstance(x,list):return [normalize(v) for v in x]
  if isinstance(x,dict):return {k:normalize(v) for k,v in x.items()}
  return x
 m=normalize(m);m['external_asset_links']={};m['packaging']='GitHub source export: frozen runtime unchanged, local links omitted, docs metadata paths normalized, portable verifier. Weights separate.'
 m['sha256']={str(q.relative_to(release)):hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(release.rglob('*')) if q.is_file() and not q.is_symlink() and q.name!='release.json' and '__pycache__' not in q.parts and q.suffix!='.pyc'}
 (release/'release.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
 # Real secrets/high-risk binaries are checked before any git staging.
 patterns=[re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),re.compile(r'AKIA[0-9A-Z]{16}')]
 findings=[];files=[];runtime_mismatches=[]
 for q in sorted(out.rglob('*')):
  if not q.is_file() or q.is_symlink() or '__pycache__' in q.parts:continue
  rel=str(q.relative_to(out))
  if q.suffix=='.pt':continue
  raw=q.read_bytes()
  if q.suffix in ('.apk','.so','.mp4') or len(raw)>=100*1024**2:findings.append({'path':rel,'kind':'unexpected_large_or_binary_asset'})
  if b'\0' not in raw:
   text=raw.decode('utf-8',errors='replace')
   for i,line in enumerate(text.splitlines(),1):
    if any(p.search(line) for p in patterns):findings.append({'path':rel,'line':i,'kind':'credential_pattern'})
  files.append({'path':rel,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
 for q in (release/'runtime').rglob('*'):
  if q.is_file() and not q.is_symlink() and '__pycache__' not in q.parts:
   r=q.relative_to(release/'runtime')
   if q.read_bytes()!=(original/'runtime'/r).read_bytes():runtime_mismatches.append(str(r))
 assert not runtime_mismatches,runtime_mismatches
 report={'created_at':time.time(),'source_release':original.name,'output':str(out),'runtime_source_unchanged':True,'runtime_mismatches':runtime_mismatches,'credential_or_binary_findings':findings,'scan_scope':'Private-key headers,GitHub token patterns,AWS access-key patterns,oversized files,APK/SO/video. Does not establish licensing of source/data.','weights_separate':weights,'normalized_metadata_files':replaced,'files':files,'git_push_performed':False,'git_commit_performed':False}
 (out/'github-preparation-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 if findings:raise SystemExit('Export prepared but not staged: inspect github-preparation-report.json findings')
 subprocess.run(['git','init','-b','main',str(out)],check=True,stdout=subprocess.PIPE)
 subprocess.run(['git','-C',str(out),'add','.'],check=True)
 subprocess.run(['git','-C',str(out),'diff','--cached','--check','--','README.md','docs/DELIVERY.md','docs/CHANGELOG.md','docs/EXPERIMENT_RESULTS.md','docs/FACTUAL_CORRECTIONS.md','docs/DIRECTORY_MAP.md','docs/GITHUB_PREPARATION.md','releases/'],check=True)
 print(json.dumps({'output':str(out),'source_files':len(files),'runtime_unchanged':True,'scan_findings':len(findings),'weights_ignored':True,'staged':True,'committed':False,'pushed':False}))
if __name__=='__main__':main()
