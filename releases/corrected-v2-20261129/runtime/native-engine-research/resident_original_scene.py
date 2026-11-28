"""Rebuild the original scene while retaining ART, native data, GLES and resources.

The whole native GameMode destructor/constructor own battle cleanup. Never zero
native objects, patch RNG, or overwrite combat state to emulate a reset.
"""
import time
import threading


class ResidentResetTimeout(TimeoutError):
    pass


def bounded_scene_rebuild(reset, retire, timeout=20):
    """A stalled native reset releases its RPC only after its component exits."""
    finished, expired = threading.Event(), threading.Event()
    def deadline():
        if not finished.is_set():
            expired.set()
            retire()
    timer = threading.Timer(timeout, deadline)
    timer.daemon = True
    timer.start()
    try:
        result = reset()
        if expired.is_set(): raise ResidentResetTimeout('Original scene reset timed out')
        return result
    except Exception as exc:
        if expired.is_set(): raise ResidentResetTimeout('Original scene reset timed out') from exc
        raise
    finally:
        finished.set()
        timer.cancel()

BASE_SCENE_RESOURCES = ('sc/ui.sc', 'sc/overlay.sc', 'sc/hud.sc',
    'sc/buildings.sc', 'sc/characters.sc', 'sc/health_bar.sc', 'sc/chr_barbarian.sc')


def rebuild_original_scene(runtime, game, renderer, step, camera_revision, progress):
    r = runtime
    started = time.perf_counter()
    context, stage = (r.read64(r.base+off) for off in (0x195f360, 0x195c078))
    progress('draining_previous_scene')
    renderer.jpeg(step=step, wait=True, camera_revision=camera_revision)
    if renderer.draw.exports_sync.pipeline_stats()['pending_gpu_copies']:
        raise RuntimeError('Previous scene still has GPU copies in flight')
    progress('releasing_original_battle')
    r.call(0xbf0940, game)
    progress('reconstructing_original_gamemode')
    r.call(0xbf0390, game)
    if context != r.read64(r.base+0x195f360) or stage != r.read64(r.base+0x195c078):
        raise RuntimeError('Resident scene rebuild changed the retained GLES context or Stage')
    return {'destructor': '0xbf0940', 'constructor': '0xbf0390',
            'seconds': time.perf_counter()-started,
            'retained_context': hex(context), 'retained_stage': hex(stage)}
