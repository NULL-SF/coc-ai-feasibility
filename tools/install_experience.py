"""Pinned, resumable player/model installer; all model/runtime sources stay frozen."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache/experience'
MANIFEST = json.loads((ROOT / 'scripts/experience-assets.json').read_text())


def run(args):
    print('\n> ' + ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def download(name):
    expected = MANIFEST['assets'][name]
    target = CACHE / name
    if target.exists() and target.stat().st_size == expected['bytes'] and digest(target) == expected['sha256']:
        print('已校验，复用下载：' + name, flush=True)
        return target
    partial = target.with_name(target.name + '.partial')
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected['bytes']:
            partial.unlink(); offset = 0
        request = urllib.request.Request(MANIFEST['base_url'] + name, headers={'Range': 'bytes=%d-' % offset} if offset else {})
        try:
            if offset != expected['bytes']:
                with urllib.request.urlopen(request, timeout=90) as response:
                    resume = offset > 0 and response.status == 206
                    if resume and not response.headers.get('Content-Range', '').startswith('bytes %d-' % offset):
                        raise RuntimeError('下载服务返回了不匹配的断点范围')
                    if not resume: offset = 0
                    last = 0
                    with partial.open('ab' if resume else 'wb') as output:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block: break
                            output.write(block); offset += len(block)
                            if time.monotonic() - last > 5:
                                print('%s %.1f%% (%d / %d MB)' % (name, offset * 100 / expected['bytes'], offset // 10**6, expected['bytes'] // 10**6), flush=True)
                                last = time.monotonic()
            if partial.stat().st_size != expected['bytes']:
                if partial.stat().st_size > expected['bytes']: partial.unlink()
                raise OSError('下载未完整，将保留断点重试')
            if digest(partial) != expected['sha256']:
                partial.unlink()
                raise RuntimeError('SHA256 不一致，将重新下载')
            partial.replace(target)
            print('SHA256 OK: ' + name, flush=True)
            return target
        except (OSError, urllib.error.URLError, http.client.HTTPException, RuntimeError) as error:
            print('下载失败（%d/3）：%s' % (attempt + 1, error), flush=True)
            if attempt == 2: raise
            time.sleep(2)
    raise RuntimeError('未完成下载：' + name)


def extract(archive, destination, marker_name, sentinel):
    marker = CACHE / (marker_name + '.extracted')
    if marker.exists() and sentinel.exists():
        print('已恢复，跳过解压：' + archive.name, flush=True)
        return
    destination.mkdir(parents=True, exist_ok=True)
    # Only archives downloaded/assembled against the committed SHA256 enter here.
    # These exact release archives were audited for paths at packaging time.
    run(['tar', '-xzf', archive, '-C', destination])
    if not sentinel.exists(): raise RuntimeError('解压后缺少预期文件：' + str(sentinel))
    marker.write_text(MANIFEST['tag'] + '\n')


def main():
    parser = argparse.ArgumentParser(description='一键安装模型检查或原生战斗界面；不启动训练。')
    parser.add_argument('--mode', choices=['player', 'model', 'showcase'], default='player')
    parser.add_argument('--no-launch', action='store_true', help='安装并检查，不进入界面或AI体验')
    parser.add_argument('--skip-system-packages', action='store_true', help='管理员已安装系统依赖时使用')
    parser.add_argument('--plan', action='store_true', help='只显示计划，不安装、不下载')
    args = parser.parse_args()
    print('Clash Offline Lab / 安装模式：%s / 目录：%s' % (args.mode, ROOT), flush=True)
    print('player=真实战斗与布阵；model=CPU模型检查；showcase=静态项目展示。所有模式都不会训练。', flush=True)
    if args.plan:
        print('计划：' + ('使用系统Python启动静态展示。' if args.mode == 'showcase' else '系统依赖 → Python3.11 → 锁定依赖 → 校验并恢复模型/引擎 → 环境与端到端检查' + (' → Android五卷与路径修复 → 启动原生界面' if args.mode == 'player' else '')))
        return
    if args.mode == 'showcase':
        if not args.no_launch: run([sys.executable, ROOT / 'tools/preview_project.py'])
        return
    import platform
    if sys.platform != 'linux' or platform.machine() != 'x86_64':
        raise RuntimeError('模型/原生界面需要 Linux x86_64。当前系统可用 --mode showcase 看项目展示。')
    if args.mode == 'player' and not Path('/dev/kvm').exists():
        raise RuntimeError('主机未提供 /dev/kvm，不能启动Android整机。请在支持KVM的主机安装；仅运行模型请使用 --mode model。')
    CACHE.mkdir(parents=True, exist_ok=True)
    if not args.skip_system_packages:
        sudo = [] if os.geteuid() == 0 else ['sudo']
        run(sudo + ['apt-get', 'update'])
        run(sudo + ['apt-get', 'install', '-y', 'curl', 'ca-certificates', 'bubblewrap', 'util-linux', 'tar', 'gzip', 'acl', 'libgl1', 'libegl1', 'libnss3', 'libx11-6', 'libxcb1', 'libxkbcommon0', 'libxcomposite1', 'libxcursor1', 'libxi6', 'libxtst6', 'libpulse0', 'libasound2', 'libxrandr2', 'libdbus-1-3'])
    if args.mode == 'player' and not os.access('/dev/kvm', os.R_OK | os.W_OK):
        sudo = [] if os.geteuid() == 0 else ['sudo']
        run(sudo + ['setfacl', '-m', 'u:%s:rw' % os.getuid(), '/dev/kvm'])
        if not os.access('/dev/kvm', os.R_OK | os.W_OK): raise RuntimeError('KVM授权后仍不可访问，请检查主机设备权限。')
    uv = shutil.which('uv') or str(Path.home() / '.local/bin/uv')
    if not Path(uv).is_file():
        installer = CACHE / 'uv-install.sh'
        run(['curl', '-fLsS', 'https://astral.sh/uv/install.sh', '-o', installer])
        run(['sh', installer])
        uv = str(Path.home() / '.local/bin/uv')
    py = ROOT / '.venv/bin/python'
    if py.exists():
        version = subprocess.check_output([str(py), '-c', 'import sys;print("%s.%s"%sys.version_info[:2])'], text=True).strip()
        if version != '3.11': raise RuntimeError('当前.venv不是Python3.11；请先将它改名保存，再重新安装。')
    else:
        run([uv, 'python', 'install', '3.11'])
        run([uv, 'venv', '--python', '3.11', '--seed', ROOT / '.venv'])
    pip_ready = subprocess.run([str(py), '-c', 'import pip'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not pip_ready: run([uv, 'pip', 'install', '--python', py, 'pip'])
    requirements = ['requirements-training.txt', 'requirements-engine.txt']
    if args.mode == 'player': requirements.append('requirements-tools.txt')
    stamp = hashlib.sha256(''.join((ROOT / n).read_text() for n in requirements).encode()).hexdigest()
    installed = CACHE / ('dependencies-' + args.mode + '.txt')
    if not installed.exists() or installed.read_text().strip() != stamp:
        run([py, '-m', 'pip', 'install', '-r', 'requirements-training.txt'])
        if args.mode == 'player': run([py, '-m', 'pip', 'install', '-r', 'requirements-tools.txt'])
        installed.write_text(stamp)
    weights = download('model-weights.tar.gz')
    engine = download('simulator-runtime.tar.gz')
    extract(weights, ROOT, 'model', ROOT / 'releases/current/checkpoints/policy.pt')
    extract(engine, ROOT, 'engine', ROOT / 'simulator-assets/android-runtime/host-bionic/system')
    run([py, 'tools/setup_delivery_links.py', '--assets-root', 'simulator-assets'])
    run([py, 'tools/check_delivery_environment.py'])
    run([py, 'releases/current/policy.py', '--device', 'cpu'])
    run([py, 'tools/verify_delivery_end_to_end.py'])
    if args.mode == 'player':
        whole = CACHE / 'android-development.tar.gz'
        expected = MANIFEST['assets'][whole.name]
        if not (whole.exists() and whole.stat().st_size == expected['bytes'] and digest(whole) == expected['sha256']):
            pieces = [download('android-development.tar.gz.part%03d' % i) for i in range(5)]
            partial = whole.with_name(whole.name + '.assembling')
            with partial.open('wb') as out:
                for piece in pieces:
                    with piece.open('rb') as source: shutil.copyfileobj(source, out, 4 * 1024 * 1024)
            if digest(partial) != expected['sha256']: raise RuntimeError('Android完整包SHA256不一致')
            partial.replace(whole)
        extract(whole, ROOT / 'simulator-assets', 'android', ROOT / 'simulator-assets/android-runtime/avd/CocReference.avd/config.ini')
        run([py, 'tools/restore_android_delivery.py', '--android-root', 'simulator-assets/android-runtime'])
    print('\n安装完成。以后在此目录运行：bash play.sh\n目录：' + str(ROOT), flush=True)
    if not args.no_launch:
        run([py, 'tools/experience.py', 'play' if args.mode == 'player' else 'ai'])


if __name__ == '__main__':
    try: main()
    except (Exception, KeyboardInterrupt) as error:
        print('\n安装未完成：%s\n解决上述错误后重跑原命令；已校验下载会复用，未完成下载会尝试断点续传。' % error, file=sys.stderr)
        sys.exit(1)
