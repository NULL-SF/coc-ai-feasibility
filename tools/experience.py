"""Player launcher: owns only processes it starts; never starts training."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / '.venv/bin/python'


def execute(args):
    return subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def port_open(port):
    import socket
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex(('127.0.0.1', port)) == 0


def play(no_browser=False, timeout=240):
    sdk = ROOT / 'simulator-assets/android-runtime/sdk'
    avd = ROOT / 'simulator-assets/android-runtime/avd'
    adb = sdk / 'platform-tools/adb'
    emulator = sdk / 'emulator/emulator'
    if not emulator.exists() or not (avd / 'CocReference.avd/config.ini').exists():
        raise RuntimeError('还没有Android环境。请先运行 bash install.sh --mode player。')
    if not Path('/dev/kvm').exists():
        raise RuntimeError('主机没有/dev/kvm；请使用支持KVM的Linux主机，或运行 bash play.sh ai 体验模型。')
    if not os.access('/dev/kvm', os.R_OK | os.W_OK):
        print('需要授予当前用户KVM访问权限，可能要求本机管理员密码……', flush=True)
        execute(([] if os.geteuid() == 0 else ['sudo']) + ['setfacl', '-m', 'u:%s:rw' % os.getuid(), '/dev/kvm'])
        if not os.access('/dev/kvm', os.R_OK | os.W_OK): raise RuntimeError('KVM授权后仍不可访问，请检查主机设备权限。')
    if port_open(8766):
        raise RuntimeError('8766端口已被占用。若是你已启动的界面，可直接打开 http://127.0.0.1:8766/；否则先停止冲突服务。')
    env = os.environ.copy()
    env.update(ANDROID_HOME=str(sdk), ANDROID_AVD_HOME=str(avd))
    logs = ROOT / 'runs/player';logs.mkdir(parents=True, exist_ok=True)
    owned = []
    handles = []
    def start(args, name):
        handle = (logs / (name + '.log')).open('a')
        handles.append(handle)
        process = subprocess.Popen(list(map(str, args)), cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        owned.append(process)
        return process
    def adb_run(*args, check=True, limit=30):
        return subprocess.run([str(adb), '-s', 'emulator-5580', *args], cwd=ROOT, env=env, capture_output=True, text=True, check=check, timeout=limit)
    try:
        devices = subprocess.check_output([str(adb), 'devices'], env=env, text=True)
        if 'emulator-5580\tdevice' in devices:
            name = adb_run('emu', 'avd', 'name').stdout.splitlines()
            if not name or name[0].strip() != 'CocReference':
                raise RuntimeError('emulator-5580不是CocReference，拒绝操作其他虚拟机。')
            print('复用已启动的 CocReference 虚拟机。', flush=True)
        else:
            print('启动 Android 虚拟机，日志：runs/player/emulator.log', flush=True)
            vm = start([emulator, '-avd', 'CocReference', '-ports', '5580,5581', '-no-window', '-no-audio', '-no-snapshot', '-accel', 'on', '-gpu', 'swiftshader_indirect', '-feature', '-Vulkan'], 'emulator')
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if owned and owned[0].poll() is not None: raise RuntimeError('Android虚拟机提前退出，请查看 runs/player/emulator.log')
            state = adb_run('shell', 'getprop', 'sys.boot_completed', check=False, limit=10)
            if state.stdout.strip() == '1': break
            time.sleep(2)
        else: raise RuntimeError('Android开机超时，请查看 runs/player/emulator.log')
        adb_run('root');adb_run('wait-for-device', limit=30)
        adb_run('forward', 'tcp:27043', 'tcp:27042')
        import frida
        def connected():
            try:
                device = frida.get_device_manager().add_remote_device('127.0.0.1:27043')
                device.enumerate_processes()
                return True
            except Exception: return False
        if not connected():
            binary = ROOT / 'android-runtime/downloads/frida-server-17.26.2-android-x86_64'
            adb_run('push', str(binary), '/data/local/tmp/coc-delivery-frida')
            adb_run('shell', 'chmod', '755', '/data/local/tmp/coc-delivery-frida')
            adb_run('shell', '/data/local/tmp/coc-delivery-frida -D -l 127.0.0.1:27042')
            for _ in range(20):
                if connected(): break
                time.sleep(.5)
            else: raise RuntimeError('无法接通Frida原生通信服务，请检查Android进程和27043端口。')
        print('原生通信已接通，启动战斗界面服务……', flush=True)
        service = start([PYTHON, 'native-engine-research/serve_original_battle.py', '--port', '8766'], 'interface')
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if service.poll() is not None: raise RuntimeError('界面服务提前退出，请查看 runs/player/interface.log')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8766/api/state', timeout=3) as response:
                    state = json.load(response)
                if state.get('error'): raise RuntimeError('原生初始化错误：%s（详情见 runs/player/interface.log）' % state['error'])
                if state.get('frame'): break
            except (urllib.error.URLError, TimeoutError): pass
            time.sleep(1)
        else: raise RuntimeError('战斗画面初始化超时，请查看 runs/player/interface.log')
        print('\n已就绪：http://127.0.0.1:8766/\n选部队卡 → 点击合法位置部署 → 开始推进。\n按 Ctrl+C 关闭本次启动的服务。远程机器需转发8766端口。', flush=True)
        if not no_browser: webbrowser.open('http://127.0.0.1:8766/')
        while service.poll() is None: time.sleep(1)
        if service.returncode: raise RuntimeError('界面服务退出，请查看 runs/player/interface.log')
    finally:
        for process in reversed(owned):
            if process.poll() is None:
                try: os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError: continue
                try: process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL);process.wait()
        for handle in handles: handle.close()


def main():
    parser = argparse.ArgumentParser(description='玩家启动菜单：不训练，不覆盖交付权重。')
    parser.add_argument('command', nargs='?', default='menu', choices=['menu', 'play', 'ai', 'check', 'doctor', 'showcase'])
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--timeout', type=int, default=240)
    args = parser.parse_args()
    command = args.command
    if command == 'menu':
        print('''\nClash Offline Lab\n1. 原生战斗与布阵（鼠标操作，需要player安装）\n2. AI完整小场景对战（命令行，无画面，不训练）\n3. 项目介绍与曲线展示\n4. 模型与引擎安装检查\n5. 环境诊断\n0. 退出''')
        commands = {'1':'play', '2':'ai', '3':'showcase', '4':'check', '5':'doctor', '0':None}
        value = input('请选择 [1-5/0]：').strip()
        if value not in commands: raise RuntimeError('请输入菜单中的数字。')
        command = commands[value]
    if command == 'play': play(args.no_browser, args.timeout)
    elif command == 'ai': execute([PYTHON, 'tools/demo_delivery_ai.py'])
    elif command == 'check': execute([PYTHON, 'tools/verify_delivery_end_to_end.py'])
    elif command == 'doctor': execute([PYTHON, 'tools/check_delivery_environment.py'])
    elif command == 'showcase':
        execute([PYTHON, 'tools/preview_project.py'] + (['--no-browser'] if args.no_browser else []))


if __name__ == '__main__':
    try: main()
    except KeyboardInterrupt: print('\n已关闭本次体验。')
    except Exception as error:
        print('启动失败：%s\n先运行 bash play.sh doctor；详细步骤见 docs/PLAYER_GUIDE.md。' % error, file=sys.stderr)
        sys.exit(1)
