"""Read DEX code to inventory native declarations and library-loading calls."""
import json
import pathlib
import zipfile

from loguru import logger
logger.remove()
from androguard.core.dex import DEX

ROOT = pathlib.Path(__file__).resolve().parent.parent
APK = ROOT / 'apk-samples/international-18.647.5.apk'
OUT = ROOT / 'native-engine-research/international-18.647.5'


def main():
    report = {'source': str(APK), 'native_methods': [], 'load_calls': [], 'startup_methods': [], 'initialization_helpers': [], 'game_creation_callers': [], 'dex_files': []}
    with zipfile.ZipFile(APK) as z:
        for name in z.namelist():
            if not (name.startswith('classes') and name.endswith('.dex') and '/' not in name):
                continue
            dex = DEX(z.read(name))
            report['dex_files'].append(name)
            for cls in dex.get_classes():
                cname = cls.get_name()
                if not (cname.startswith('Lcom/supercell/') or cname == 'Lsmxuhbhxh/B;'):
                    continue
                for method in cls.get_methods():
                    identity = {'dex': name, 'class': cname, 'method': method.get_name(), 'descriptor': method.get_descriptor()}
                    if method.get_access_flags() & 0x100:
                        report['native_methods'].append(identity)
                    code = method.get_code()
                    if code is None:
                        continue
                    lines = []
                    offset = 0
                    for ins in code.get_bc().get_instructions():
                        lines.append({'offset': offset, 'instruction': ins.get_name(), 'operands': ins.get_output()})
                        offset += ins.get_length()
                    if any('loadLibrary' in x['operands'] or 'Ljava/lang/System;->load(' in x['operands'] for x in lines):
                        report['load_calls'].append({**identity, 'instructions': lines})
                    if method.get_name() in ('onCreate', '<clinit>') and ('GameApp' in cname or 'Application' in cname):
                        report['startup_methods'].append({**identity, 'instructions': lines})
                    if method.get_name() in ('loadNativeLibraries', 'loadLibG') or cname == 'Lsmxuhbhxh/B;':
                        report['initialization_helpers'].append({**identity, 'instructions': lines})
                    if any('->createGameMain(' in x['operands'] for x in lines):
                        report['game_creation_callers'].append({**identity, 'instructions': lines})
            print('Inspected', name, flush=True)
    dst = OUT / 'dex-initialization.json'
    dst.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({'dex_files': len(report['dex_files']), 'native_methods': len(report['native_methods']),
                      'load_calls': [{k: v for k, v in x.items() if k != 'instructions'} for x in report['load_calls']],
                      'output': str(dst)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
