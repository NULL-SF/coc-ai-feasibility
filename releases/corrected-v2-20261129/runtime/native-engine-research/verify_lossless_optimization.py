"""Full original-state regression and concurrent browser/AI performance check.

Uses the historical slow-reader TH11 trace as an immutable reference. No new
mechanism audit hooks are installed during the performance measurement.
"""
import asyncio
import gzip
import hashlib
import json
import statistics
import threading
import time
import urllib.request
from playwright.async_api import async_playwright
from engine_runtime import ROOT, OUT
from original_battle_client import OriginalBattleClient

BASE = 'http://127.0.0.1:8766'


def api(path, value=None):
    request = urllib.request.Request(BASE+'/api/'+path, data=None if value is None else json.dumps(value).encode(),
                                    headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def baseline_regression():
    state = api('state')
    case = json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0]
    if state['scenario_id'] != 'baseline' or state['frame']['step'] != 0:
        state = api('create', {'scenario': case})
    expected = json.load(gzip.open(OUT/'matrix/baseline.run1.json.gz', 'rt'))['frames']
    while not state['frame']['ended']:
        step = state['frame']['step']
        count = min(120, len(expected)-1-step)
        state = api('advance', {'steps': count, 'actions': [dict(a, offset=a['step']-step) for a in case['actions'] if step <= a['step'] < step+count]})
    assert api('export')['frames'] == expected
    client = OriginalBattleClient()
    frames = []
    while client.after < len(expected)-1:
        frames.extend(client.pull(limit=137))
    assert frames == expected
    assert not client.pull()
    result = {'passed': True, 'frames': len(frames), 'json_and_binary_all_complete_frames_equal': True}
    (ROOT/'android-runtime/packed-baseline-regression.json').write_text(json.dumps(result, indent=2))
    print('Baseline:', result, flush=True)
    return client


async def main():
    for _ in range(120):
        try:
            api('state')
            break
        except Exception:
            await asyncio.sleep(1)
    previous_client = baseline_regression()
    scenario = json.loads((OUT/'th11-comprehensive.json').read_text())
    await asyncio.to_thread(api, 'create', {'scenario': scenario})
    try:
        previous_client.pull()
    except urllib.error.HTTPError as error:
        assert error.code == 400
    else:
        raise AssertionError('Old AI cursor was silently accepted after reset')
    print('TH11 ready, loading slow-reader reference', flush=True)
    expected = await asyncio.to_thread(lambda: json.load(gzip.open(ROOT/'android-runtime/th11-loaded-headless-full.json.gz', 'rt'))['frames'])
    client = OriginalBattleClient()
    consumed = []
    pull_metrics = []
    ai_errors = []
    stop = threading.Event()

    def consume():
        paused = False
        try:
            while not stop.is_set():
                began = time.perf_counter()
                frames = client.pull(limit=73)
                elapsed = (time.perf_counter()-began)*1000
                if frames:
                    first = len(consumed)
                    assert frames == expected[first:first+len(frames)], ('AI state mismatch', first)
                    consumed.extend(frames)
                    pull_metrics.append({'ms': elapsed, 'frames': len(frames), 'backlog': client.latest_step-client.after})
                if client.after == len(expected)-1:
                    return
                # Explicitly test a slow/temporarily stalled AI consumer.
                if client.after > 500 and not paused:
                    paused = True
                    time.sleep(3)
                else:
                    time.sleep(.08)
        except Exception as exc:
            ai_errors.append(repr(exc))

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={'width': 1600, 'height': 1100})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        await page.goto(BASE)
        await page.wait_for_function('state!==null && frameMeta!==null')
        before = await page.evaluate('({step:state.frame.step,checksum:state.frame.native_checksum,commands:state.commands.length})')
        await page.click('#zoomin')
        await page.wait_for_function('!cameraBusy && !cameraPending && nativeCommit===null && Math.abs(localView.scale-1)<.0001 && Math.abs(localView.dx)<.1 && Math.abs(localView.dy)<.1')
        box = await page.locator('#frame').bounding_box()
        await page.mouse.move(box['x']+box['width']/2, box['y']+box['height']/2)
        await page.mouse.down()
        await page.mouse.move(box['x']+box['width']/2+120, box['y']+box['height']/2+30, steps=12)
        await page.mouse.up()
        await page.wait_for_function('!cameraBusy && !cameraPending && nativeCommit===null && Math.abs(localView.scale-1)<.0001 && Math.abs(localView.dx)<.1 && Math.abs(localView.dy)<.1')
        after = await page.evaluate('({step:state.frame.step,checksum:state.frame.native_checksum,commands:state.commands.length})')
        assert before == after
        await page.click('#fit')
        await page.wait_for_function('!cameraBusy && !cameraPending && nativeCommit===null && Math.abs(localView.scale-1)<.0001 && Math.abs(localView.dx)<.1 && Math.abs(localView.dy)<.1')
        await page.evaluate('''window.presented=[];window.measure=true;const c=document.createElement('canvas');c.width=160;c.height=90;const ctx=c.getContext('2d',{willReadFrequently:true});let previous=null;
function sample(){const img=document.querySelector('#frame');if(window.measure&&playing&&img.width){try{ctx.drawImage(img,0,0,160,90);const pixels=ctx.getImageData(0,0,160,90).data;let hash=2166136261;for(let i=0;i<pixels.length;i++)hash=Math.imul(hash^pixels[i],16777619);if(hash!==previous){window.presented.push({t:performance.now(),step:state.frame.step});previous=hash;}}catch(e){}}requestAnimationFrame(sample);}sample();''')
        thread = threading.Thread(target=consume, daemon=True)
        thread.start()
        started = time.monotonic()
        await page.evaluate('startPlayback(true,true)')
        phase_samples = []
        while True:
            await page.wait_for_timeout(5000)
            state = await page.evaluate('state')
            phase_samples.append(state['phase_timings_ms'])
            print('TH11 optimized:', state['frame']['step'], state['playback'], 'AI:', client.after, flush=True)
            assert not state.get('error') and not errors and not ai_errors, (state.get('error'), errors, ai_errors)
            if state['frame']['ended']:
                break
            assert time.monotonic()-started < 240, 'Playback did not sustain useful real-time throughput'
        elapsed = time.monotonic()-started
        await page.evaluate('window.measure=false')
        samples = await page.evaluate('window.presented')
        await page.screenshot(path=str(ROOT/'android-runtime/th11-optimized-complete.png'), full_page=True)
        await asyncio.to_thread(thread.join, 30)
        stop.set()
        assert not thread.is_alive() and not ai_errors
        assert len(consumed) == len(expected) and consumed == expected
        actual = await asyncio.to_thread(api, 'export')
        assert actual['frames'] == expected, 'Production full-state regression failed'
        assert len(actual['commands']) == 57 and all(c['result'] == 0 for c in actual['commands'])
        final_state = await asyncio.to_thread(api, 'state')
        assert final_state['image_step'] == expected[-1]['step'], 'Final image is stale'
        intervals = [b['t']-a['t'] for a,b in zip(samples,samples[1:])]
        result = {'passed': True, 'official_client_reference': False,
                  'scope': 'local Chromium complete TH11 battle with concurrent lossless AI binary reader; no mechanism audit hooks; SSH not measured',
                  'all_original_ticks_retained': True, 'full_frames_equal_slow_reference': len(expected),
                  'ai_frames_equal_slow_reference': len(consumed), 'ai_stall_seconds_tested': 3,
                  'old_episode_cursor_rejected': True, 'accepted_commands': len(actual['commands']),
                  'final_step': expected[-1]['step'], 'final_destruction': expected[-1]['destruction'],
                  'display_fps': (len(samples)-1)*1000/(samples[-1]['t']-samples[0]['t']),
                  'median_frame_ms': statistics.median(intervals), 'p95_frame_ms': sorted(intervals)[int(len(intervals)*.95)],
                  'max_frame_ms': max(intervals), 'playback_wall_seconds_including_poll_wait': elapsed,
                  'ai_pull_median_ms': statistics.median(x['ms'] for x in pull_metrics),
                  'ai_pull_p95_ms': sorted(x['ms'] for x in pull_metrics)[int(len(pull_metrics)*.95)],
                  'max_ai_backlog_steps': max(x['backlog'] for x in pull_metrics),
                  'camera_preserves_native_state_and_does_not_deploy': True,
                  'final_image_step': final_state['image_step'], 'browser_errors': errors,
                  'phase_samples': phase_samples,
                  'source_sha256': {name: hashlib.sha256((ROOT/'native-engine-research'/name).read_bytes()).hexdigest()
                     for name in ['native_fast_observer.py','native_visual_stepper.py','packed_battle_observations.py','serve_original_battle.py','render_original_scene.py','pipelined_original_readback.py','native_jpeg_transport.c','original_battle_client.py']}}
        (ROOT/'android-runtime/th11-lossless-optimization-verification.json').write_text(json.dumps(result, indent=2))
        print(json.dumps({k:v for k,v in result.items() if k not in ('phase_samples','source_sha256')}), flush=True)
        await browser.close()


if __name__ == '__main__':
    asyncio.run(main())
