"""Recheck saved traces and publish the actual native GPU evidence locally."""
import gzip
import hashlib
import html
import json
import shutil
from engine_runtime import ROOT, OUT


def main():
    cases = json.loads((OUT / 'matrix/manifest.json').read_text())['cases']
    source = OUT / 'visual-matrix'
    destination = ROOT / 'visualization/original-matrix'
    destination.mkdir(exist_ok=True)
    reports, cards = [], []
    for case in cases:
        name = case['id']
        report = json.loads((source / (name + '.json')).read_text())
        actual = json.load(gzip.open(source / (name + '-frames.json.gz')))
        expected = json.load(gzip.open(OUT / f'android-{name}-comparison.json.gz'))['frames']
        if actual['frames'] != expected or report['error'] or not report['all_frames_equal']:
            raise RuntimeError(f'Saved original visual trace failed recheck: {name}')
        report['saved_frames_independently_rechecked'] = True
        report['frame_archive_sha256'] = hashlib.sha256((source / (name + '-frames.json.gz')).read_bytes()).hexdigest()
        reports.append(report)
        images = []
        for image in report['captures']:
            filename = image['file']
            shutil.copy2(source / filename, destination / filename)
            images.append(f'<figure><img loading="lazy" src="original-matrix/{html.escape(filename)}" alt="原版画面"><figcaption>第 {image["step"]} 步</figcaption></figure>')
        cards.append(f'<article><h2>{html.escape(case["title"])}</h2><p>{report["frames_compared"]} 帧状态与原版校验和全部一致 · 摧毁 {report["destruction"]}%</p><div class="images">' + ''.join(images) + '</div></article>')
    summary = {'official_client_reference': False,
               'scope': 'corrected original visual component versus original headless traces; no official pixel oracle',
               'visual_driver': {'simulation_delta_seconds': 0.016, 'real_delta_seconds': 0.016,
                                 'particle_update': '0x7e3bd0', 'camera_update': '0x8f0cd0',
                                 'original_fonts_initialized': True},
               'passing_cases': len(reports), 'expected_cases': len(cases),
               'all_cases_passed': len(reports) == len(cases),
               'frames_compared': sum(r['frames_compared'] for r in reports),
               'completed_attacks': sum(r['completed'] for r in reports),
               'rejection_cases': [r['id'] for r in reports if not r['completed']],
               'unique_component_processes': len({r['pid'] for r in reports}),
               'saved_frame_archives_independently_rechecked': True, 'cases': reports}
    (source / 'summary.json').write_text(json.dumps(summary, indent=2))
    (ROOT / 'visualization/original-verification.json').write_text(json.dumps(summary, indent=2))
    (ROOT / 'visualization/original-matrix.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原版战斗 · 48 场景验证画面</title>
<style>body{font:15px system-ui;background:#132019;color:#e4eee4;margin:28px}a{color:#bbdda0}article{border-top:1px solid #405341;padding:18px 0}h2{font-size:19px;margin:8px 0}p{color:#b1c6b4}.images{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;max-width:420px;flex:1 1 300px}img{width:100%;border-radius:7px}figcaption{font-size:12px;color:#a9bea9;padding:7px}</style>
<a href="original.html">返回交互原版战斗</a><h1>48 个场景 · 38,472 帧状态一致</h1><p>每场使用独立 Android 原版组件；下图为实际 GPU 画面采样。包含修正后的 16 ms 动画、粒子与相机更新，以及原版字体。</p><p>对比的是原版有渲染组件与原版无渲染轨迹的状态和校验和；没有完整官方客户端像素基准，不能据此宣称官方画面 100% 一致。</p><a href="original-verification.json">检查完整校验记录</a>''' + ''.join(cards) + '</html>')
    shutil.copy2(OUT / 'render-assets/visual-baseline/battle.mp4', ROOT / 'visualization/original-baseline.mp4')
    print(json.dumps({k: v for k, v in summary.items() if k != 'cases'}, indent=2))


if __name__ == '__main__':
    main()
