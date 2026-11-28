"""Validate the served visual battle against all baseline native trace frames."""
import gzip
import hashlib
import json
import subprocess
import time
import urllib.request
from engine_runtime import ROOT, OUT

URL = 'http://127.0.0.1:8766'


def api(path, value=None):
    data = None if value is None else json.dumps(value).encode()
    request = urllib.request.Request(URL + '/api/' + path, data=data,
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def main():
    reference = json.load(gzip.open(OUT / 'android-baseline-comparison.json.gz'))['frames']
    scenario = json.loads((OUT / 'matrix/manifest.json').read_text())['cases'][0]
    output = OUT / 'render-assets/visual-baseline'
    output.mkdir(exist_ok=True)
    state = api('state')
    if state['frame']['step'] != 0:
        from probe_first_battle import SCENARIO
        state = api('create', {'scenario': dict(scenario, layout=scenario.get('layout', SCENARIO))})
    captured = []
    started = time.monotonic()
    while True:
        with urllib.request.urlopen(URL + '/api/frame.jpg') as response:
            pixels = response.read()
        name = f'{len(captured):05}.jpg'
        (output / name).write_bytes(pixels)
        captured.append({'step': state['frame']['step'], 'file': name,
                         'jpeg_sha256': hashlib.sha256(pixels).hexdigest()})
        if state['frame']['ended']:
            break
        step = state['frame']['step']
        actions = [dict(a, offset=a['step'] - step) for a in scenario['actions']
                   if step <= a['step'] < step + 4]
        state = api('advance', {'steps': 4, 'actions': actions})
        if state['frame']['step'] % 100 == 0:
            print('original visual battle step', state['frame']['step'], flush=True)
        if state['frame']['step'] > 2000:
            raise RuntimeError('Baseline did not terminate')
    actual = api('export')
    mismatches = [{'step': a['step'], 'different_fields': [k for k in a if a[k] != b.get(k)]}
                  for a, b in zip(actual['frames'], reference) if a != b]
    report = {'pid': state['pid'], 'frames_compared': len(actual['frames']),
              'expected_frames': len(reference), 'mismatches': mismatches,
              'all_frames_equal': actual['frames'] == reference,
              'command_results': actual['commands'], 'completed': state['frame']['ended'],
              'destruction': state['frame']['destruction'], 'captured_frames': captured,
              'elapsed_seconds': time.monotonic() - started, 'official_client_reference': False,
              'comparison_scope': 'original visual component versus historical original headless component',
              'initialization': actual['initialization']}
    (OUT / 'native-visual-baseline-verification.json').write_text(json.dumps(report, indent=2))
    with gzip.open(OUT / 'native-visual-baseline-frames.json.gz', 'wt') as f:
        json.dump(actual, f)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '15.625',
                    '-i', str(output / '%05d.jpg'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-crf', '19', '-movflags', '+faststart', str(output / 'battle.mp4')], check=True)
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ('captured_frames', 'initialization', 'command_results')}, indent=2), flush=True)
    if not report['all_frames_equal'] or not report['completed']:
        raise RuntimeError('Original visual battle validation failed')


if __name__ == '__main__':
    main()
