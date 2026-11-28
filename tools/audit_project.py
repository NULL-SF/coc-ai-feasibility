"""Conservative code inventory. Unreferenced scripts are candidates, not trash."""
import ast
import hashlib
import json
import shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
SKIP={'.venv','international-18.647.5','android-runtime','apk-samples','__pycache__','archive'}

def run():
    files=[p for p in ROOT.rglob('*.py') if not set(p.relative_to(ROOT).parts)&SKIP]
    by_name={p.stem:p for p in files};incoming={p:[] for p in files}
    for p in files:
        try:tree=ast.parse(p.read_text())
        except SyntaxError:continue
        names=set()
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):names.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node,ast.ImportFrom) and node.module:names.add(node.module.split('.')[0])
            elif isinstance(node,ast.Constant) and isinstance(node.value,str):
                for name in by_name:
                    if name+'.py' in node.value:names.add(name)
        for name in names:
            if name in by_name and by_name[name]!=p:incoming[by_name[name]].append(str(p.relative_to(ROOT)))
    rows=[]
    for p in sorted(files):
        rel=str(p.relative_to(ROOT));name=p.name
        category=('core' if rel.startswith('coc_battle/') else 'tool' if rel.startswith('tools/') else
                  'verification' if name.startswith(('verify_','audit_','benchmark_','run_android_matrix','validate_')) else
                  'research' if name.startswith(('probe_','inspect_','recover_','analyze_','map_','trace_')) else 'runtime_or_support')
        rows.append({'path':rel,'category':category,'referenced_by':incoming[p],
                     'unreferenced_entrypoint_candidate':not incoming[p],
                     'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    removed=[]
    # Python bytecode is reproducible; none of the source/evidence/raw assets is deleted.
    for folder in [ROOT/'native-engine-research/__pycache__',ROOT/'coc_battle/__pycache__',ROOT/'tools/__pycache__']:
        if folder.exists():
            size=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file());shutil.rmtree(folder)
            removed.append({'path':str(folder.relative_to(ROOT)),'bytes':size})
    report={'version':1,'policy':'Unreferenced scripts may be CLI entrypoints; retain until replacement and full reference checks exist.',
            'files':rows,'removed_reproducible_caches':removed,
            'frontend_compatibility_links':['visualization/index.html','visualization/original.html','visualization/original.js','visualization/original.css',
                                            'visualization/configuration.html','visualization/configuration.js',
                                            'visualization/editor.html','visualization/editor.js','visualization/api-client.js']}
    (ROOT/'docs/project-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'python_files':len(rows),'removed_caches':removed}))
if __name__=='__main__':run()
