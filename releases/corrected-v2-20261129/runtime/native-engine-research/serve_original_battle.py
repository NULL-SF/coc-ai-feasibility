"""Local interactive original-native battle and GPU frame server.

Owns one resident offline ART component. Whole original GameMode teardown and
construction reset battles while retaining native data, resource cache and GLES.
"""
import argparse
import base64
import atexit
import contextlib
import io
import hashlib
import json
import math
import os
import subprocess
import sys
import signal
import struct
import socket
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from PIL import Image
from engine_runtime import ROOT, OUT
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from native_scene_session import bootstrap
from native_visual_stepper import create_stepper
from original_particle_assets import prepare_particle_assets
from native_scene_battle import load_battle, object_counts
from original_scene_resources import preload_swf, preload_cached_swf, preload_resource
from resident_original_scene import rebuild_original_scene, BASE_SCENE_RESOURCES, bounded_scene_rebuild, ResidentResetTimeout
from render_original_scene import SceneRenderer
from input_validation import integer
from extended_scenario import validate_scenario
from original_deployment_actions import validate_kind
from reinforcement_selection import validate_sequence
from native_coordinates import world_to_raw
from scenario_visual_resources import resource_paths
from packed_battle_observations import PackedObservations
from live_video_transport import LiveVideo, packet_bytes
from saved_configuration import SavedConfiguration

from coc_battle.compute import select_battle_backend
from native_presentation_clock import NativePresentationClock

SERVICE_STARTED = time.time()
SERVICE_REVISION = 'official-actions-v3-20261123'
LOADED_SOURCES = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                  for name in ('serve_original_battle.py', 'extended_scenario.py', 'level_configuration.py',
                               'offense_options.py', 'scenario_visual_resources.py', 'native_command_queue.py',
                               'native_command_observer.py', 'original_deployment_actions.py', 'reinforcement_selection.py',
                               'native_scene_battle.py', 'extended_battle_inputs.py',
                               'native_visual_stepper.py', 'render_original_scene.py', 'resident_original_scene.py')}

def compute_status():
    renderer = getattr(globals().get('battle'), 'renderer', None)
    backend = getattr(renderer, 'gpu_backend', None)
    hardware = backend.get('hardware_accelerated') if backend else None
    gpu=getattr(globals().get('battle'),'gpu_execution',None)
    selection=select_battle_backend('auto') if gpu is None else dict(requested='gpu',preferred='gpu',actual='gpu',fallback_reason=None)
    return dict(revision=SERVICE_REVISION, started=SERVICE_STARTED, loaded_sources=LOADED_SOURCES,
                battle=selection, battle_device='cpu' if gpu is None else 'gpu',
                battle_compute_device=None if gpu is None else gpu.metadata['device'],
                rendering_device='gpu' if hardware is True else 'cpu' if hardware is False else 'unknown',
                rendering_backend=backend, video_encoding_device='cpu',
                timing_mode='native-frame-accumulator',
                native_timing=getattr(globals().get('battle'), 'native_timing', None), policy_mode='manual')

configurations = SavedConfiguration(ROOT/'android-runtime/saved-configuration.json')

CHARACTERS = ['barbarian', 'archer', 'goblin', 'giant', 'wall_breaker',
              'balloon', 'wizard', 'healer', 'dragon']
from native_command_observer import COMMANDS

RESOURCES = r'''
const b=Process.getModuleByName('libg.so').base;let missing=[];
Interceptor.attach(b.add(0x109c560),{onEnter(a){this.path=a[0].readUtf8String();},onLeave(v){if(v.isNull()&&missing.length<200)missing.push(this.path);}});
for(const off of [0x11093c0,0x1109640])Interceptor.attach(b.add(off),{onEnter(a){if(a[0].isNull()&&missing.length<200){let name='';try{name=a[1].readUtf8String();}catch(e){}missing.push({entry:off,export:name,caller:this.returnAddress.sub(b).toString(),trace:Thread.backtrace(this.context,Backtracer.ACCURATE).map(p=>p.sub(b).toString())});}}});
rpc.exports={resetResources(){missing=[];},missing(){return missing;}};
'''


class Battle:
    def load_scene(self, runtime, game, scenario):
        return load_battle(runtime, game, scenario, batch_initial=True)

    def enter_scene(self, runtime, game, level):
        runtime.call(0xbf3270, game)

    def wants_combat_controls(self):
        return os.environ.get('COC_ORIGINAL_CONTROLS', '1') == '1'

    def __init__(self):
        self.lock = threading.RLock()
        self.input_lock = threading.Lock()
        self.archive_lock = threading.Lock()
        self.pid = None
        self.runtime = self.renderer = self.env = None
        self.gpu_execution = None
        self.jpeg = b''
        self.frames = []
        self.packed_frames = []
        self.commands = []
        self.error = None
        self.revision = 0
        self.playing = False
        self.offline_export = os.environ.get('COC_OFFLINE_EXPORT') == '1'
        self.play_demo = False
        self.pending_actions = []
        self.wakeup = threading.Event()
        self.changed = threading.Condition()
        self.worker = None
        self.live_state = None
        self.playback = {}
        self.battle_id = None
        self.phase_timings = {}
        self.camera_revision = 0
        self.camera_states = {}
        self.image_metadata = {}
        self.video = LiveVideo()

        self.loading = {'active': False, 'stage': 'idle'}
        self.creation_info = {}
        self.original_controls = False
        self.native_input_routes = {}
        self.presentation_active = False
        self.presentation_time = None
        self.presentation_windows = False
        self.interactive_until = 0.0
        self.presentation_worker = threading.Thread(target=self.run_presentation, daemon=True)
        self.presentation_worker.start()

    def progress(self, stage):
        events = self.loading.get('events', []) + [{'stage':stage, 'elapsed':round(time.time()-self.loading.get('started',time.time()),3)}]
        self.loading = dict(self.loading, stage=stage, events=events)

    def stop(self):
        self.playing = False
        self.wakeup.clear()
        if self.pid:
            subprocess.run([str(ROOT / 'android-runtime/sdk/platform-tools/adb'),
                            '-s', 'emulator-5580', 'shell', 'kill', '-9', str(self.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.pid = None
        runtime, self.runtime = self.runtime, None
        if runtime:
            try:
                runtime.session.detach()
            except Exception:
                pass
        self.runtime = self.renderer = self.env = None
        self.gpu_execution = None
        self.stepper = self.resource_observer = self.command_observer = None
        self.original_controls = False

    def runtime_detached(self, runtime, reason, crash=None):
        """Invalidate cached UI state when the actual Android process is lost."""
        if runtime is not self.runtime:
            return
        self.error = f'Android battle process disconnected: {reason}; recreate the battle after restoring Android'
        self.playing = False
        self.wakeup.clear()
        self.original_controls = False
        if self.live_state:
            self.live_state = dict(self.live_state, error=self.error, playing=False,
                                   original_controls=False)
        with self.changed:
            self.changed.notify_all()

    def observe(self):
        e = self.env
        return self.runtime.rpc.observe(hex(e.level), hex(e.mode), hex(e.attacker),
                                        e.inventory, e.step_index)

    def update_presentation(self):
        if self.original_controls:
            now = time.monotonic()
            elapsed = 0 if self.presentation_time is None else max(0, now-self.presentation_time)
            self.presentation_time = now
            self.presentation_active = self.stepper.exports_sync.update_deployment_feedback(hex(self.game), elapsed)
            return elapsed
        return 0.0

    def image(self, delta=0.0, *, frame_updated=False):
        elapsed = 0.0
        if self.original_controls and not self.offline_export:
            elapsed = self.update_presentation()
            if not self.playing and elapsed > 0:
                # Paused combat still needs the original presentation update:
                # zero simulation delta, actual elapsed presentation delta.
                # This refreshes native 3D viewport/LOD/pose dependencies after
                # deployment without advancing logic, input polling or ticks.
                self.renderer.draw.exports_sync.update_views(0.0, elapsed)
            # After the final logic tick, original CombatHUD still needs wall
            # time for its end delay, native result constructor and animation.
            # No further combat ticks or commands are executed here.
            if not frame_updated:
                self.presentation_windows = bool(self.stepper.exports_sync.refresh_original_controls(
                    elapsed if self.frames and self.frames[-1]['ended'] else 0.0, elapsed))
        # Native popup/pressed-button animations use the bounded GPU pipeline.
        # A changed logic step or camera still requires its exact first image.
        interactive = self.presentation_windows or time.monotonic() < self.interactive_until
        changed_frame = (self.renderer.last_image_step != self.env.step_index or
                         self.renderer.last_camera_revision != self.camera_revision)
        sequence = self.renderer.last_sequence
        jpeg = bytes(self.renderer.jpeg(delta if frame_updated else elapsed if self.frames and self.frames[-1]['ended'] else delta, step=self.env.step_index,
                     # The final logic/camera frame is synchronous. Subsequent
                     # result animation frames can use the same bounded GPU
                     # pipeline as live playback without touching observations.
                     wait=self.offline_export or (not self.playing and not self.frames[-1]['ended'] and (changed_frame or not interactive)) or
                          (self.frames[-1]['ended'] and changed_frame),
                     camera_revision=self.camera_revision))
        if sequence and sequence == self.renderer.last_sequence:
            return
        with self.changed:
            self.jpeg = jpeg
            self.revision += 1
            camera_revision = self.renderer.last_camera_revision
            self.image_metadata = {'revision': self.revision, 'step': self.renderer.last_image_step,
                'camera_revision': camera_revision, 'camera': self.camera_states.get(camera_revision, {}).get('pose'),
                'battle_id': self.battle_id, 'width': 1280, 'height': 720, 'created': time.time()}
            self.changed.notify_all()
        self.video.publish(jpeg, dict(self.image_metadata))

    def projection(self):
        rpc = self.renderer.draw.exports_sync
        return [rpc.to_world(hex(self.game), x, y) for x, y in [(0, 0), (1280, 0), (0, 720)]]

    @staticmethod
    def world_to_screen(projection, world):
        p, q, r = projection
        a, b = (q['x']-p['x'])/1280, (q['y']-p['y'])/1280
        c, d = (r['x']-p['x'])/720, (r['y']-p['y'])/720
        det = a*d-b*c
        dx, dy = world['x']-p['x'], world['y']-p['y']
        return {'x': (d*dx-c*dy)/det, 'y': (a*dy-b*dx)/det}

    def camera(self, value):
        with self.lock:
            if not self.renderer or self.error:
                raise RuntimeError(self.error or 'Create a battle first')
            rpc = self.renderer.draw.exports_sync
            current = rpc.camera(hex(self.game), None)
            before_projection = self.projection()
            target = dict(current)
            op = value.get('op')
            if op not in ('fit', 'move', 'viewport'):
                raise ValueError('Unknown camera operation')
            if self.original_controls:
                self.stepper.exports_sync.cancel_original_pointers(hex(self.game))
                self.native_input_routes.clear()
            if op == 'fit':
                # Derive map pixel extent from the actual native projection.
                p, q, r = [rpc.to_world(hex(self.game), x, y) for x, y in [(0, 0), (1280, 0), (0, 720)]]
                a, b = (q['x'] - p['x']) / 1280, (q['y'] - p['y']) / 1280
                c, d = (r['x'] - p['x']) / 720, (r['y'] - p['y']) / 720
                det = a * d - b * c
                points = [((d * (x - p['x']) - c * (y - p['y'])) / det,
                           (a * (y - p['y']) - b * (x - p['x'])) / det)
                          for x, y in [(0, 0), (48, 0), (48, 48), (0, 48)]]
                width = max(x for x, y in points) - min(x for x, y in points)
                height = max(y for x, y in points) - min(y for x, y in points)
                target['zoom'] *= min(1120 / width, 600 / height)
                fitted = rpc.camera(hex(self.game), dict(target, zoom=max(.1, min(3, target['zoom']))))
                center = self.world_to_screen(self.projection(), {'x':24,'y':24})
                target.update(x=fitted['x']+(center['x']-640)/fitted['zoom'],
                              y=fitted['y']+(center['y']-360)/fitted['zoom'])
            elif op == 'move':
                dx, dy = value.get('dx', 0), value.get('dy', 0)
                factor = value.get('factor', 1)
                if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (dx, dy, factor)) or abs(dx) > 2560 or abs(dy) > 1440 or not .5 <= factor <= 2:
                    raise ValueError('Invalid camera input')
                target.update(x=current['x'] - dx / current['zoom'], y=current['y'] - dy / current['zoom'], zoom=current['zoom'] * factor)
            elif op == 'viewport':
                if value.get('base_camera_revision') != self.camera_revision:
                    raise ValueError('Camera changed; wait for the current camera frame before committing')
                scale, dx, dy = value.get('scale', 1), value.get('dx', 0), value.get('dy', 0)
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (scale, dx, dy)) or not .05 <= scale <= 20 or abs(dx)>20000 or abs(dy)>20000:
                    raise ValueError('Invalid viewport transform')
                p, q, r = before_projection
                u, v = (640-dx)/scale, (360-dy)/scale
                wanted = {'x':p['x']+(q['x']-p['x'])*u/1280+(r['x']-p['x'])*v/720,
                          'y':p['y']+(q['y']-p['y'])*u/1280+(r['y']-p['y'])*v/720}
                target['zoom'] = max(.1, min(3, current['zoom']*scale))
                actual = rpc.camera(hex(self.game), target)
                where = self.world_to_screen(self.projection(), wanted)
                target = dict(actual, x=actual['x']+(where['x']-640)/actual['zoom'],
                              y=actual['y']+(where['y']-360)/actual['zoom'])
            else:
                raise ValueError('Unknown camera operation')
            target['zoom'] = max(.1, min(3, target['zoom']))
            result = rpc.camera(hex(self.game), target)
            self.camera_revision += 1
            after_projection = self.projection()
            self.camera_states[self.camera_revision] = {'pose': result, 'projection': after_projection}
            points = [self.world_to_screen(after_projection, p) for p in before_projection]
            applied = {'scale': ((points[1]['x']-points[0]['x'])/1280+(points[2]['y']-points[0]['y'])/720)/2,
                       'dx':points[0]['x'], 'dy':points[0]['y']}
            self.image()
            self.live_state = self.state()
            return dict(self.live_state, camera=result, applied_transform=applied, camera_revision=self.camera_revision)

    def create(self, scenario, *, component_metadata=None):
        scheduled = scenario.get('actions', [])
        scenario = validate_scenario(scenario)
        if not isinstance(scheduled, list) or len(scheduled) > 100:
            raise ValueError('At most 100 preset commands')
        inventory = {i['data'] for i in scenario['army'] + scenario.get('spells', []) + scenario.get('heroes', [])}
        actions = []
        for item in scheduled:
            step = integer(item['step'], 0, 15999)
            validate_kind(item, scenario)
            if item['kind'] in ('ability', 'unload', 'hero_mode'):
                item.setdefault('x', 0)
                item.setdefault('y', 0)
            for key in ('x', 'y'):
                if isinstance(item[key], bool) or not isinstance(item[key], (int, float)) or not math.isfinite(item[key]) or not -64 <= item[key] <= 128:
                    raise ValueError('Invalid preset coordinate')
            actions.append({k: item[k] for k in ('step', 'kind', 'data', 'x', 'y', 'source', 'slot', 'group_index', 'mode') if k in item})
        scenario['actions'] = sorted(actions, key=lambda a: a['step'])
        self.loading = {'active': True, 'stage': 'waiting_for_previous_frame', 'started': time.time()}
        self.playing = False
        self.wakeup.clear()
        with self.lock:
            with self.input_lock:
                self.pending_actions = []
            self.play_demo = False
            self.playback = {}
            warm = bool(self.runtime and self.renderer and self.env and not self.error and self.gpu_execution is None and os.environ.get('COC_FORCE_COLD_START') != '1')
            previous_step, previous_camera = (self.env.step_index if self.env else 0), self.camera_revision
            self.creation_info = {'mode':'resident' if warm else 'cold', 'started':time.time()}
            if not warm:
                self.progress('starting_android_process')
                self.stop()
            self.error = None
            self.camera_revision = 0
            self.camera_states = {}
            self.placement_hint_hidden = False
            self.commands = []
            self.native_input_routes.clear()
            self.presentation_windows = False
            self.interactive_until = 0.0
            with self.archive_lock:
                self.frames, self.packed_frames = [], []
                self.battle_id = uuid.uuid4().hex
            try:
                if warm:
                    # Some live native effects can block the whole GameMode
                    # destructor. Retire only this owned Android component and
                    # reload the requested scene if the resident reset stalls.
                    owned_runtime, owned_pid = self.runtime, self.pid
                    def retire_stalled_reset():
                        if self.runtime is owned_runtime and self.pid == owned_pid:
                            subprocess.run([str(ROOT/'android-runtime/sdk/platform-tools/adb'),
                                            '-s', 'emulator-5580', 'shell', 'kill', '-9', str(owned_pid)],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
                    def reset_scene():
                        if self.original_controls:
                            self.stepper.exports_sync.stop_original_controls()
                            self.original_controls = False
                        return rebuild_original_scene(self.runtime, self.game, self.renderer,
                                                      previous_step, previous_camera, self.progress)
                    try:
                        self.creation_info['original_reset'] = bounded_scene_rebuild(reset_scene, retire_stalled_reset)
                    except ResidentResetTimeout:
                        self.stop()
                        result = self.create(scenario)
                        self.creation_info['recovered_from_reset_timeout'] = True
                        return result
                    if os.environ.get('COC_TRACE_RESOURCES', '1') == '1':
                        self.stepper.exports_sync.reset_resources()
                else:
                    metadata = component_metadata or json.loads(subprocess.check_output([
                        sys.executable, str(ROOT / 'native-engine-research/start_art_render_component.py'),
                        '--output',os.environ.get('COC_ART_METADATA_PATH',str(ROOT/'android-runtime/current-art-component.json'))], text=True))
                    self.pid = metadata['pid']
                    with contextlib.redirect_stdout(sys.stderr):
                        self.runtime, self.initialization = bootstrap(self.pid, metadata['window'], progress=self.progress,report_path=Path(os.environ.get('COC_SCENE_REPORT_PATH',str(OUT/'native-scene-session.json'))))
                    runtime = self.runtime
                    runtime.session.on('detached', lambda reason, crash=None:
                                       self.runtime_detached(runtime, reason, crash))
                    if self.initialization['events'][-1]['stage'] != 'original_visual_gamemode_constructed':
                        raise RuntimeError(self.initialization['events'][-1])
                    self.game = int(self.initialization['events'][-1]['pointer'], 16)
                self.progress('loading_battle_effects')
                r = self.runtime
                bootstrap_resources = r.session.create_script(RESOURCES)
                bootstrap_resources.load()
                self.resource_observer = bootstrap_resources
                # Reacquire original scene references from the retained manager;
                # only missing resources go through the original file loader.
                paths = list(BASE_SCENE_RESOURCES) if warm else []
                paths += ['sc/vfx_env.sc', 'sc/vfx_character.sc', 'sc/vfx_spells.sc', 'sc/building_bases.sc']
                # Native selection/deployment constructs the same range meshes
                # as the editor. Cache-only image lookup in d1bbb0 leaves a
                # null texture which d1c2f0 dereferences on the first card tap.
                paths += ['image/range.png', 'image/rangeSolid.png', 'image/flare.png']
                paths += resource_paths(scenario)
                loader = preload_cached_swf if warm else preload_swf
                for path in dict.fromkeys(paths):
                    print('preloading_original_visual_asset',path,flush=True)
                    if path.endswith('.sc'):
                        loader(r, path)
                    else:
                        # Model/texture dependencies must finish loading before
                        # the first native hero view consumes them. The original
                        # synchronous resource loader handles these file types.
                        preload_resource(r, path)
                self.progress('constructing_battle')
                if os.environ.get('COC_BATTLE_ENGINE','cpu')=='gpu':
                    raise ValueError('GPU battle simulation is retired; use CPU. GPU rendering remains enabled.')
                self.env = self.load_scene(r, self.game, scenario)
                self.enter_scene(r, self.game, self.env.level)
                if not warm:
                    self.renderer = SceneRenderer(r, self.game)
                self.camera_states[0] = {'pose':self.renderer.draw.exports_sync.camera(hex(self.game), None),
                                         'projection':self.projection()}
                if warm:
                    self.stepper.exports_sync.reset_commands(hex(self.env.level))
                else:
                    self.stepper = create_stepper(r, COMMANDS.replace('__LEVEL__', hex(self.env.level)),
                                                  RESOURCES if os.environ.get('COC_TRACE_RESOURCES', '1') == '1' else None)
                self.bootstrap_missing_resources = bootstrap_resources.exports_sync.missing()
                bootstrap_resources.unload()
                self.resource_observer = self.stepper
                self.command_observer = self.stepper
                self.packed_observations = PackedObservations(self.stepper.exports_sync)
                self.stepper.exports_sync.verify_observer(hex(self.env.level), hex(self.env.mode), hex(self.env.attacker), self.env.inventory, self.env.step_index)
                initial = self.observe()
                self.progress('preparing_particle_assets')
                self.particle_asset_slots, self.particle_asset_preload = prepare_particle_assets(r)
                initial_frame = self.observe()
                if initial != initial_frame:
                    raise RuntimeError('Particle asset preparation changed original initial state')
                # The JS slow reader and CModule reader are independently
                # checked above and in the complete packed snapshot below.
                # Avoid thousands of duplicate per-field Python/Frida RPCs.
                initial_packet = self.stepper.exports_sync.snapshot_packed(hex(self.env.level), hex(self.env.mode),
                    hex(self.env.attacker), self.env.inventory, self.env.step_index)
                if self.packed_observations.decode(initial_packet, -1, 1) != [initial_frame]:
                    raise RuntimeError('Binary initial observation differs from historical reader')
                with self.archive_lock:
                    self.frames = [initial_frame]
                    self.packed_frames = self.packed_observations.last_packets.copy()
                if self.wants_combat_controls():
                    self.progress('creating_original_combat_hud')
                    self.stepper.exports_sync.initialize_original_controls(hex(self.game))
                    self.original_controls = True
                    self.presentation_time = time.monotonic()
                    if self.observe() != initial_frame:
                        raise RuntimeError('Original CombatHUD initialization changed combat state')
                self.native_timing = self.stepper.exports_sync.presentation_defaults(hex(self.game))
                self.frame_clock = NativePresentationClock(**self.native_timing)
                self.progress('rendering_first_frame')
                self.image()
                self.renderer.gpu_backend = self.renderer.draw.exports_sync.gpu_info()
                if scenario.get('configuration_policy') in ('full-attack-defense-v1','input-levels-v1') or scenario.get('id') in ('th11-comprehensive', 'th11-original-controls', 'th11-clan-war'):
                    self.camera({'op': 'fit'})
                self.live_state = self.state()
                return self.live_state
            except Exception as exc:
                self.error = self.describe_error(exc)
                raise
            finally:
                finished = time.time()
                self.creation_info.update(pid=self.pid, elapsed_seconds=round(finished-self.creation_info['started'],3), error=self.error)
                self.loading = dict(self.loading, active=False, finished=finished, stage='error' if self.error else 'ready')

    def describe_error(self, exc):
        try:
            missing = self.resource_observer.exports_sync.missing()
        except Exception:
            missing = []
        return str(exc) + ('; unloaded original resources: ' + repr(missing) if missing else '')

    def state(self, include_visual_counts=False):
        counts = None
        if self.renderer and include_visual_counts and not self.error:
            try:
                with self.lock:
                    counts = self.renderer.draw.exports_sync.object_counts()
            except Exception as exc:
                self.error = self.describe_error(exc)
                self.playing = False
                self.wakeup.clear()
                if self.live_state:
                    self.live_state = dict(self.live_state, error=self.error, playing=False)
        return {'compute':compute_status(), 'creation':self.creation_info, 'original_controls':self.original_controls, 'playing': self.playing, 'demo': self.play_demo, 'playback': self.playback, 'frame': self.frames[-1] if self.frames else None,
                'commands': self.commands[-100:], 'revision': self.revision,
                'pid': self.pid, 'error': self.error,
                'inventory_metadata': [{k: v for k, v in x.items() if k != 'pointer'} for x in self.env.inventory] if self.env else [],
                'scenario_id': self.env.scenario.get('id') if self.env else None,
                'attacker_townhall':self.env.scenario.get('attacker',{}).get('town_hall_lvl',0)+1 if self.env else None,
                'townhall':next((o['lvl']+1 for o in self.env.scenario['layout']['buildings'] if o['data']==1000001),None) if self.env else None,
                'mode_info': getattr(self.env, 'mode_info', None),
                'battle_id': self.battle_id,
                'image_step': self.renderer.last_image_step if self.renderer else None,
                'camera_revision': self.camera_revision,
                'camera': self.camera_states.get(self.camera_revision, {}).get('pose'),
                'video_transport': dict(self.video.metrics),
                'phase_timings_ms': self.phase_timings,
                'visual_objects': counts,
                'official_client_equivalence_verified': False,
                'resource_diagnostic_hook': os.environ.get('COC_TRACE_RESOURCES', '1') == '1',
                'renderer': 'original libg Stage/GLES; browser displays GPU JPEG readback'}

    def validate_actions(self, actions, project=True):
        if len(actions) > 100:
            raise ValueError('At most 100 queued actions')
        for a in actions:
            if 'battle_id' in a and a['battle_id'] != self.battle_id:
                raise ValueError('Command belongs to an expired battle')
            validate_kind(a, self.env.scenario)
            if a['kind']=='spell' and a.get('source')=='donated':
                # Native spell loader requires the donated zero-based level (dl).
                # Derive it from the actual castle inventory, as HeadlessBattle does.
                a['donated_level']=next(o['lvl'] for o in self.env.scenario['attacker']['alliance_units'] if o['id']==a['data'])
            if a['kind'] in ('ability', 'unload', 'hero_mode'):
                a.setdefault('x', 0)
                a.setdefault('y', 0)
            if ('screen_x' in a) and ('screen_y' in a):
                for key, maximum in [('screen_x', 1280), ('screen_y', 720)]:
                    if not isinstance(a[key], (int, float)) or not math.isfinite(a[key]) or not 0 <= a[key] <= maximum:
                        raise ValueError('Screen coordinates out of bounds')
                if not project:
                    continue
                if 'camera_revision' in a:
                    if a.get('battle_id') != self.battle_id or a['camera_revision'] not in self.camera_states:
                        raise ValueError('Deployment frame belongs to an expired battle/camera')
                    p, q, r = self.camera_states[a['camera_revision']]['projection']
                    u, v = a['screen_x']/1280, a['screen_y']/720
                    a.update(x=p['x']+(q['x']-p['x'])*u+(r['x']-p['x'])*v,
                             y=p['y']+(q['y']-p['y'])*u+(r['y']-p['y'])*v)
                else:
                    a.update(self.renderer.draw.exports_sync.to_world(hex(self.game), a['screen_x'], a['screen_y']))
            for key in ('x', 'y'):
                if not isinstance(a[key], (int, float)) or not math.isfinite(a[key]) or not -64 <= a[key] <= 128:
                    raise ValueError('Deployment coordinate outside bounded research input')

    def advance(self, value, *, render=True, visual_frame=None):
        with self.lock:
            if value.get('expected_battle_id') is not None and value['expected_battle_id']!=self.battle_id:
                raise ValueError('当前战场已切换，未向新战场发送旧回放指令')
            if not self.env or self.error:
                raise RuntimeError(self.error or 'Create a battle first')
            steps = integer(value.get('steps', 4), 0 if visual_frame is not None else 1, 240)
            actions = value.get('actions', [])
            self.validate_actions(actions)
            validate_sequence([dict(a,offset=a.get('offset',i)) for i,a in enumerate(actions)],self.env.scenario,self.commands)
            by_offset = {}
            for index, action in enumerate(actions):
                offset = integer(action.get('offset', index), 0, 239)
                by_offset.setdefault(offset, []).append(action)
            try:
                started = time.perf_counter()
                previous_step = self.env.step_index
                index = 0
                command_results = []
                total = max(steps, max(by_offset, default=-1) + 1)
                if visual_frame is not None:
                    self.stepper.exports_sync.begin_presentation_frame(hex(self.game), visual_frame['real'], self.frame_clock.accumulator)
                while index < total and not self.frames[-1]['ended']:
                    for action in by_offset.get(index, []):
                        queued = self.stepper.exports_sync.queue(hex(self.env.mode), hex(self.env.level), action,
                                                                 world_to_raw(action['x']), world_to_raw(action['y']))
                        self.env.queued.append(dict(action, pointer=int(queued['pointer'], 16),
                                                    command_type=queued['command_type']))
                    # The original visual component needs Stage/frame work
                    # while newly activated 3D actors initialize their poses.
                    # Do not let a large API advance defer all native draws
                    # for hundreds of visual ticks. Headless workers have a
                    # separate path; every combat observation remains retained.
                    boundary = min([i for i in by_offset if i > index] + [total,index+16])
                    packet = self.stepper.exports_sync.advance_packet(
                        hex(self.env.mode), hex(self.env.level), hex(self.env.attacker),
                        self.env.inventory, self.env.step_index, boundary-index, visual_frame is None)
                    payload_size, metadata_size = struct.unpack_from('<II', packet)
                    if len(packet) != 8+payload_size+metadata_size:
                        raise RuntimeError('Truncated native observation/command packet')
                    payload = memoryview(packet)[8:8+payload_size]
                    command_results.extend(json.loads(packet[8+payload_size:]))
                    frames = self.packed_observations.decode(payload, self.env.step_index, boundary-index)
                    self.env.step_index += len(frames)
                    with self.archive_lock:
                        self.frames.extend(frames)
                        self.packed_frames.extend(self.packed_observations.last_packets)
                    index += len(frames)
                    if index < total and visual_frame is None:
                        self.image()
                if visual_frame is not None:
                    self.frame_clock.commit(self.env.step_index - previous_step)
                    self.presentation_windows = bool(self.stepper.exports_sync.end_presentation_frame(
                        hex(self.game), visual_frame['simulation'], visual_frame['real'], self.frame_clock.accumulator))
                observed_at = time.perf_counter()
                for result in command_results:
                    # Native allocator can reuse a command address within one batch.
                    # Consume submission metadata in FIFO order; native observed
                    # kind/data/position/result remain authoritative.
                    match = next((i for i, a in enumerate(self.env.queued)
                                  if hex(a['pointer']) == result['pointer']), None)
                    item = self.env.queued.pop(match) if match is not None else {}
                    self.commands.append({k: v for k, v in {**item, **result}.items() if k != 'pointer'})
                if not self.placement_hint_hidden and any(c['result'] == 0 and c.get('kind') in ('troop', 'hero') for c in self.commands):
                    # Browser commands bypass the original touch handler. Keep
                    # its placement hint lifecycle in sync using the original
                    # UI setter; this does not alter battle objects or ticks.
                    self.runtime.call(0x852c00, self.runtime.read64(self.runtime.base + 0x1950420), 0)
                    self.placement_hint_hidden = True
                image_started = time.perf_counter()
                if render:
                    self.image(visual_frame['real'] if visual_frame is not None else (self.env.step_index - previous_step) * 0.016, frame_updated=visual_frame is not None)
                elif self.original_controls:
                    self.stepper.exports_sync.refresh_original_controls(0.0, 0.0)
                image_ended = time.perf_counter()
                self.phase_timings = {'ticks_and_all_observations': round((observed_at-started)*1000, 3),
                                      'commands': round((image_started-observed_at)*1000, 3),
                                      'image': round((image_ended-image_started)*1000, 3),
                                      'steps': self.env.step_index-previous_step}
                self.live_state = self.state()
                return self.live_state
            except Exception as exc:
                self.error = self.describe_error(exc)
                raise RuntimeError(self.error) from exc

    def touch(self, value, *, defer_image=False):
        if 'events' in value:
            return self.touch_batch(value)
        with self.lock:
            if not self.original_controls or self.error:
                raise ValueError(self.error or 'Original controls are unavailable')
            if value.get('battle_id') != self.battle_id or value.get('camera_revision') != self.camera_revision:
                raise ValueError('Wait for the current battle/camera frame before touching')
            kind = value.get('kind')
            if kind not in ('down', 'move', 'up', 'cancel', 'tap'):
                raise ValueError('Invalid pointer event')
            x, y = value.get('x'), value.get('y')
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (x, y)) or not 0 <= x <= 1280 or not 0 <= y <= 720:
                raise ValueError('Pointer position outside the native surface')
            pointer_id = integer(value.get('id', 0), 0, 9)
            self.interactive_until = time.monotonic() + .75
            self.play_demo = False
            before = self.stepper.exports_sync.pending_command_count()
            phases = ('down', 'up') if kind == 'tap' else (kind,)
            event = None
            # Age existing UI before input can create a new three-second message.
            self.update_presentation()
            for phase in phases:
                event = self.stepper.exports_sync.touch(hex(self.game), phase, x, y, pointer_id)
            pending = self.stepper.exports_sync.pending_command_count()
            if value.get('auto_play') is True and kind in ('up', 'tap') and event.get('route') == 'world' and pending > before and not self.playing:
                self.set_playing({'playing': True, 'demo': False})
            # Only execution advances combat time. Selection and UI animations
            # can update while paused without dropping any native logic ticks.
            if not self.playing and pending > before:
                self.advance({'steps': 1},render=not defer_image)
            elif not self.playing and not defer_image:
                self.image()
            self.live_state = self.state()
            return dict(self.live_state, input=event)

    def touch_batch(self, value):
        """Ordered input packet: network acknowledgements do not pace gestures."""
        requested = time.perf_counter()
        events = value.get('events')
        if not isinstance(events, list) or not 1 <= len(events) <= 128:
            raise ValueError('Expected 1..128 pointer events')
        with self.lock:
            acquired = time.perf_counter()
            acknowledgements = []
            for event in events:
                if not isinstance(event, dict):
                    raise ValueError('Invalid pointer event')
                if event.get('battle_id') != self.battle_id or event.get('camera_revision') != self.camera_revision:
                    raise ValueError('Wait for the current battle/camera frame before touching')
                pointer_id = integer(event.get('id', 0), 0, 9)
                kind = event.get('kind')
                route = self.native_input_routes.get(pointer_id)
                if kind not in ('down', 'move', 'up', 'cancel'):
                    raise ValueError('Invalid pointer phase in packet')
                if kind == 'down' and route is not None:
                    self.touch(dict(event,kind='cancel',auto_play=False),defer_image=True)
                    self.native_input_routes.pop(pointer_id, None)
                if kind != 'down' and route is None:
                    acknowledgements.append({'kind':kind,'route':None,'cancelled':True})
                    continue
                actual = dict(event)
                if route == 'world' and kind in ('move','up') and event.get('moved'):
                    actual['kind'] = 'cancel'
                result = self.touch(actual, defer_image=True)
                info = result['input']
                acknowledgements.append(info)
                if actual['kind'] == 'down':
                    self.native_input_routes[pointer_id] = info['route']
                elif actual['kind'] in ('up','cancel'):
                    self.native_input_routes.pop(pointer_id, None)
            if not self.playing:
                self.image()
            self.live_state = self.state()
            return dict(self.live_state, inputs=acknowledgements,
                        input_packet={'events':len(events),'lock_wait_ms':round((acquired-requested)*1000,3),
                                      'processing_ms':round((time.perf_counter()-acquired)*1000,3)})

    def set_playing(self, value):
        if not value.get('playing'):
            # Stop scheduling immediately, then wait for the current tick batch.
            self.playing = False
            self.wakeup.clear()
        with self.lock:
            if not self.env or self.error:
                raise RuntimeError(self.error or 'Create a battle first')
            self.playing = bool(value.get('playing')) and not self.frames[-1]['ended']
            self.play_demo = bool(value.get('demo', False))
            if self.playing:
                self.wall_origin = time.monotonic() - self.env.step_index * .016
                self.frame_time = time.monotonic() - self.frame_clock.frame_seconds
                if self.worker is None:
                    self.worker = threading.Thread(target=self.run_playback, daemon=True)
                    self.worker.start()
                self.wakeup.set()
            else:
                self.image()
            self.live_state = self.state()
            return self.live_state

    def export_frame(self, value):
        """Advance one fixed-duration native presentation frame for MP4 export."""
        if not self.offline_export:
            raise ValueError('Export frames require a dedicated COC_OFFLINE_EXPORT renderer')
        delta = value.get('seconds', 1 / 30)
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or not 0 < delta <= .1:
            raise ValueError('Export frame seconds must be in (0, .1]')
        with self.lock:
            if self.playing or not self.env or self.error:
                raise RuntimeError(self.error or 'Export requires a paused battle')
            if value.get('expected_battle_id') != self.battle_id:
                raise ValueError('Export battle changed')
            if self.frames[-1]['ended']:
                if value.get('actions'):
                    raise ValueError('Cannot submit commands after battle end')
                self.stepper.exports_sync.update_deployment_feedback(hex(self.game), delta)
                self.renderer.draw.exports_sync.update_views(0.0, delta)
                self.presentation_windows = bool(self.stepper.exports_sync.refresh_original_controls(delta, delta))
                self.image(delta, frame_updated=True)
                self.live_state = self.state()
                return dict(self.live_state, settlement=self.stepper.exports_sync.inspect_settlement())
            frame = self.frame_clock.begin(delta)
            if value.get('demo'):
                step = self.env.step_index
                value = dict(value, actions=[dict(a, offset=a['step'] - step)
                    for a in self.env.scenario.get('actions', [])
                    if step <= a['step'] < step + frame['ticks']])
            return self.advance(dict(value, steps=frame['ticks']), visual_frame=frame)

    def enqueue(self, actions):
        # Receipt must not wait for GLES, readback or any native RPC.
        with self.input_lock:
            if self.loading.get('active') or self.error or not self.env:
                raise RuntimeError(self.error or 'Battle is not ready')
            if not self.playing:
                raise RuntimeError('Playback is paused')
            self.validate_actions(actions, project=False)
            if len(self.pending_actions) + len(actions) > 100:
                raise ValueError('At most 100 pending commands')
            self.play_demo = False
            self.pending_actions.extend(actions)
            return {'queued': len(self.pending_actions)}

    def run_presentation(self):
        # Native presentation keeps updating while combat is paused, including
        # hero deployment/LOD dependencies even when no error text is active.
        # This pump never invokes logic ticks, input polling or commands.
        next_frame = time.monotonic()
        while True:
            # Spend the frame budget on rendering, rather than adding a fixed
            # 50 ms sleep AFTER every native draw. End-screen MovieClips need
            # continuous presentation time even though combat has stopped.
            ended = bool(self.frames and self.frames[-1]['ended'])
            interactive = self.presentation_windows or time.monotonic() < self.interactive_until
            interval = 1/60 if ended or interactive else .05
            now = time.monotonic()
            time.sleep(max(0, next_frame-now))
            next_frame = max(next_frame, time.monotonic()) + interval
            if self.offline_export or self.playing or not self.original_controls or self.loading.get('active') or self.error:
                continue
            if not self.lock.acquire(blocking=False):
                continue
            try:
                if not self.playing and self.original_controls and not self.loading.get('active') and not self.error:
                    self.image()
            except Exception as exc:
                self.error = self.describe_error(exc)
            finally:
                self.lock.release()

    def run_playback(self):
        last_image = None
        while True:
            self.wakeup.wait()
            if not self.playing:
                continue
            started = time.monotonic()
            try:
                with self.lock:
                    if not self.playing:
                        continue
                    step = self.env.step_index
                    started = time.monotonic()
                    # Original bf8cf8 accumulator; visuals use actual frame
                    # elapsed, while logic admission has the original 100ms cap.
                    visual_frame = self.frame_clock.begin(started - self.frame_time)
                    self.frame_time = started
                    steps = visual_frame['ticks']
                    if self.play_demo:
                        actions = [dict(a, offset=a['step']-step)
                                   for a in self.env.scenario.get('actions', [])
                                   if step <= a['step'] < step+steps]
                    else:
                        with self.input_lock:
                            actions = [dict(a, offset=i) for i, a in
                                       enumerate(self.pending_actions[:steps])]
                            del self.pending_actions[:steps]
                    result = self.advance({'steps': steps, 'actions': actions}, visual_frame=visual_frame)
                    now = time.monotonic()
                    if last_image is not None:
                        dt = now-last_image
                        self.playback = {'server_fps': round(1/dt, 1),
                                         'simulation_speed': round((self.env.step_index-step)*.016/dt, 2),
                                         'native_target_fps': round(1/self.frame_clock.frame_seconds, 2),
                                         'timing_mode':'native-frame-accumulator'}
                    last_image = now
                    if result['frame']['ended']:
                        self.playing = False
                        self.wakeup.clear()
                    self.live_state = dict(result, playing=self.playing, playback=dict(self.playback))
                    wait = max(0.0, started + self.frame_clock.frame_seconds - time.monotonic())
            except Exception as exc:
                self.error = str(exc)
                self.playing = False
                self.wakeup.clear()
                if self.live_state:
                    self.live_state = dict(self.live_state, playing=False, error=self.error)
                continue
            if wait > 0:
                time.sleep(wait)
            else:
                # Yield outside the engine lock after an over-budget frame.
                # The next frame admits elapsed through the native 100ms cap.
                time.sleep(.001)

    def export(self):
        with self.lock:
            return {'scenario': self.env.scenario, 'frames': self.frames, 'commands': self.commands,
                    'initialization': self.initialization, 'official_client_reference': False,
                    'scope': 'original native visual battle component, not the full signed official client'}

    def observations(self, after=-1, limit=120, battle_id=None, binary=False):
        # Retain all ticks for the entire battle. A slow AI consumer can catch
        # up by cursor; this is not a latest-state poll or a bounded ring.
        with self.archive_lock:
            if battle_id is not None and battle_id != self.battle_id:
                raise ValueError('Battle changed; restart the observation cursor')
            if isinstance(after, bool) or after < -1 or not 1 <= limit <= 240:
                raise ValueError('Invalid observation cursor or limit')
            latest = len(self.frames)-1
            if after > latest:
                raise ValueError('Observation cursor is ahead of this battle')
            frames = self.frames[after+1:after+1+limit]
            result = {'battle_id': self.battle_id, 'frames': frames,
                    'next_after': frames[-1]['step'] if frames else after,
                    'latest_step': latest,
                    'has_more': after+len(frames) < latest,
                    'tick_seconds': .016, 'retention': 'all_ticks_until_reset'}
            if binary:
                result['payload'] = b''.join(self.packed_frames[after+1:after+1+limit])
                del result['frames']
            return result


battle = Battle()
atexit.register(battle.stop)


def jpeg_frame_packet(metadata, jpeg, preview_profile=None):
    metadata = dict(metadata, codec='jpeg')
    if preview_profile:
        width, quality, _ = preview_profile
        with Image.open(io.BytesIO(jpeg)) as image:
            image.thumbnail((width, width * 9 // 16), Image.Resampling.BILINEAR)
            output = io.BytesIO()
            image.save(output, format='JPEG', quality=quality)
            metadata.update(width=image.width, height=image.height)
            jpeg = output.getvalue()
    return packet_bytes(metadata, jpeg)


class Handler(SimpleHTTPRequestHandler):
    def parse_request(self):
        # Observed forwarding envelope: exactly 0x09 plus twelve zero bytes.
        # Normalize only this known prefix before the HTTP parser; requests
        # still pass ordinary parsing and are dispatched exactly once.
        prefix = b'\x09' + b'\x00' * 12
        if self.raw_requestline.startswith(prefix):
            request = self.raw_requestline[len(prefix):]
            if request.startswith((b'GET ', b'POST ', b'HEAD ')):
                self.raw_requestline = request
        return super().parse_request()

    def end_headers(self):
        # Explicit framing for VSCode/SSH forwarding proxies. Streaming bodies
        # keep this connection until EOF; it must never be reused afterward.
        self.close_connection = True
        self.send_header('Connection', 'close')
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def send_error(self, code, message=None, explain=None):
        # BaseHTTPRequestHandler otherwise emits HTML before API dispatch,
        # including when a forwarded request has a malformed method prefix.
        self.close_connection = True
        self.respond(code, {'error': 'HTTP request rejected: '+str(message or code),
                            'code': 'invalid_http_request', 'pre_dispatch': True})

    def respond(self, status, data, content_type='application/json; charset=utf-8', headers=None):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        for key, value in (headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        self.wfile.write(data)

    def serve_frames(self, target, video):
        # JPEG compatibility clients cannot use inter-frame video compression.
        # Send a bounded preview rate and size, rather than full-size GPU JPEGs
        # at the native render rate over a potentially slow forwarded connection.
        query = parse_qs(urlsplit(self.path).query)
        preview = query.get('preview', ['0'])[0] if not video else '0'
        preview_profile = {'1': (960, 60, 12), '2': (640, 50, 8)}.get(preview)
        if not video and query.get('snapshot') == ['1']:
            with target.changed:
                metadata, jpeg = dict(target.image_metadata), target.jpeg
            self.respond(200, jpeg_frame_packet(metadata, jpeg, preview_profile),
                         'application/x-coc-frames')
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/x-coc-frames')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        self.connection.settimeout(10)
        session = target.video.subscribe() if video else None
        revision = -1
        next_preview = 0.0
        try:
            while True:
                if session:
                    with session.condition:
                        session.condition.wait_for(lambda: session.queue or session.closed, timeout=1)
                        if session.closed:
                            break
                        data = session.queue.popleft() if session.queue else packet_bytes({'type':'heartbeat'}, b'')
                else:
                    if preview_profile:
                        time.sleep(max(0.0, next_preview - time.monotonic()))
                    metadata = None
                    with target.changed:
                        target.changed.wait_for(lambda: target.revision != revision, timeout=1)
                        if revision == target.revision:
                            data = packet_bytes({'type':'heartbeat'}, b'')
                        else:
                            revision = target.revision
                            metadata, jpeg = dict(target.image_metadata, codec='jpeg'), target.jpeg
                    if metadata is not None:
                        if preview_profile:
                            next_preview = time.monotonic() + 1.0 / preview_profile[2]
                        data = jpeg_frame_packet(metadata, jpeg, preview_profile)
                self.wfile.write(data)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            if session:
                target.video.unsubscribe(session)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/compute':
            self.respond(200, compute_status())
            return
        if path.startswith('/api/editor/'):
            try:
                from original_layout_session import get_session
                editor=get_session()
                if path=='/api/editor/state':self.respond(200,editor.state())
                elif path=='/api/editor/export':self.respond(200,editor.export(parse_qs(urlsplit(self.path).query).get('battle_id',[None])[0]))
                elif path=='/api/editor/progress':self.respond(200,editor.scene.loading)
                elif path in ('/api/editor/video','/api/editor/frames'):
                    self.serve_frames(editor.scene,path.endswith('/video'))
                elif path=='/api/editor/objects':
                    with editor.lock:
                        self.respond(200,editor.hud.exports_sync.objects(hex(editor.scene.env.level)))
                elif path=='/api/editor/projection':
                    with editor.lock:
                        if not editor.ready or editor.error:raise ValueError(editor.error or 'Editor not ready')
                        self.respond(200,{'points':editor.scene.projection()})
                elif path=='/api/editor/controls':
                    with editor.lock:self.respond(200,editor.hud.exports_sync.controls())
                else:self.respond(404,{'error':'Unknown editor endpoint'})
            except Exception as exc:self.respond(400,{'error':str(exc)})
            return
        if path == '/api/frame.jpg':
            self.respond(200, battle.jpeg, 'image/jpeg')
        elif path in ('/api/video', '/api/frames'):
            self.serve_frames(battle, path == '/api/video')
        elif path == '/api/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            revision = -1
            try:
                while True:
                    with battle.changed:
                        battle.changed.wait_for(lambda: battle.revision != revision, timeout=15)
                        revision, jpeg = battle.revision, battle.jpeg
                    if not jpeg:
                        continue
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' +
                                     str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        elif path == '/api/live-state':
            self.respond(200, battle.live_state or {'frame': None})
        elif path == '/api/view-state':
            value = dict(battle.live_state or {'frame': None, 'error': battle.error})
            if value['frame'] is not None:
                value['frame'] = {k: v for k, v in value['frame'].items() if k != 'entities'}
            self.respond(200, value)
        elif path == '/api/progress':
            value = dict(battle.loading)
            value['elapsed'] = round(value.get('finished', time.time()) - value.get('started', time.time()), 1)
            self.respond(200, value)
        elif path == '/api/state':
            if battle.loading.get('active'):
                self.respond(200, {'frame':None, 'error':None, 'loading':True})
            else:
                with battle.lock:
                    self.respond(200, battle.state(include_visual_counts=True))
        elif path == '/api/original-controls':
            with battle.lock:
                self.respond(200, battle.stepper.exports_sync.inspect_combat_hud() if battle.original_controls else {'enabled': False})
        elif path == '/api/projection':
            with battle.lock:
                self.respond(200, {'battle_id':battle.battle_id,'camera_revision':battle.camera_revision,'points':battle.projection()})
        elif path == '/api/export':
            self.respond(200, battle.export())
        elif path == '/api/observation-schema':
            with battle.archive_lock:
                self.respond(200, {'format': 'coc-observations-v1', 'byte_order': 'little', 'magic': 0x31434f43,
                    'battle_id': battle.battle_id, 'tick_seconds': .016,
                    'header_u32': ['magic', 'step', 'clock', 'native_checksum', 'destruction', 'ended', 'entity_count', 'inventory_count'],
                    'inventory_u32': ['data', 'count', 'level'],
                    'entity_struct': '<Q10i', 'entity_fields': ['native_data_pointer', 'id', 'kind', 'village', 'data', 'x_raw', 'y_raw', 'hp_raw', 'max_hp_raw', 'hp_component_active', 'hp_present'],
                    'data_names': dict(battle.packed_observations.data_names),
                    'retention': 'all_ticks_until_reset', 'order': 'header,inventory,entities; repeated for each tick'})
        elif path in ('/api/observations', '/api/observations.bin'):
            query = parse_qs(urlsplit(self.path).query)
            try:
                binary = path.endswith('.bin')
                result = battle.observations(int(query.get('after', ['-1'])[0]),
                             int(query.get('limit', ['120'])[0]), query.get('battle_id', [None])[0], binary=binary)
                if binary:
                    self.respond(200, result.pop('payload'), 'application/octet-stream',
                                 {'X-Coc-'+key.replace('_', '-'): value for key, value in result.items()})
                else:
                    self.respond(200, result)
            except ValueError as exc:
                self.respond(400, {'error': str(exc)})
        elif path == '/api/configuration/native':
            from original_layout_scene import serialize_original_level,serialize_original_avatar
            with battle.lock:
                try:
                    if battle.env is None or battle.error:
                        self.respond(409,{'error':battle.error or 'Original battle is not ready'})
                    else:
                        r=battle.runtime;e=battle.env
                        self.respond(200,{'battle_id':battle.battle_id,'step':e.step_index,
                            'village':serialize_original_level(r,e.level),
                            'attacker':serialize_original_avatar(r,e.attacker),
                            'defender':serialize_original_avatar(r,e.defender),
                            'source':'original native serializers','official_client_equivalence_verified':False})
                except Exception as error:
                    self.respond(400,{'error':str(error)})
        elif path == '/api/draft-context':
            from coc_battle.draft_context import build_draft_context
            try:
                with battle.lock:
                    if battle.env is None or battle.error:
                        self.respond(409, {'error': battle.error or 'Battle is not ready'})
                    else:
                        self.respond(200, build_draft_context(battle.env.scenario))
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(400, {'error': str(exc)})
        elif path == '/api/structured-input':
            from coc_battle.structured_input import build_structured_input
            try:
                query = parse_qs(urlsplit(self.path).query)
                phase = query.get('phase', ['battle'])[0]
                with battle.lock:
                    if battle.env is None or battle.error:
                        self.respond(409,{'error':battle.error or 'Battle is not ready'})
                    else:
                        self.respond(200,build_structured_input(battle.env.scenario,
                            None if phase == 'draft' else battle.observe(), episode_id=battle.battle_id,
                            phase=phase, visibility=query.get('visibility', [None])[0]))
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(400, {'error': str(exc)})
        elif path == '/api/layout-library':
            try:
                from layout_library import entries
                value=parse_qs(urlsplit(self.path).query).get('townhall',[None])[0]
                self.respond(200, {'entries':entries(int(value) if value is not None else None)})
            except (ValueError, TypeError) as exc:
                self.respond(400, {'error':str(exc)})
        elif path == '/api/configuration/saved':
            try:
                self.respond(200, configurations.read(battle.env.scenario if battle.env else None))
            except Exception as exc:
                self.respond(400, {'error':str(exc)})
        elif path == '/api/scenario':
            with battle.lock:
                self.respond(200, {'scenario':battle.env.scenario if battle.env else None})
        elif path == '/api/configuration/townhalls':
            from full_configuration import SUPPORTED
            # Research matrix fixtures are retained offline, not offered as battles.
            self.respond(200, {'townhalls':SUPPORTED})
        elif path == '/api/coverage':
            report = ROOT/'android-runtime/feature-coverage-audit.json'
            if report.exists():
                self.respond(200, json.loads(report.read_text()))
            else:
                self.respond(404, {'error':'Coverage audit has not been generated'})
        else:
            if path == '/':
                self.path = '/original.html'
            super().do_GET()

    def do_POST(self):
        try:
            size = int(self.headers.get('Content-Length', 0))
            maximum=2097152 if urlsplit(self.path).path=='/api/layout-library/import' else 131072
            if not 0 < size <= maximum:
                raise ValueError('Invalid request size')
            data = json.loads(self.rfile.read(size))
            path = urlsplit(self.path).path
            if path.startswith('/api/editor/'):
                from original_layout_session import get_session
                editor=get_session()
                if path=='/api/editor/create':
                    with configurations.lock:
                        if 'expected_configuration_revision' in data:
                            configurations.check_revision(data['expected_configuration_revision'])
                        configuration_revision = configurations.read()['revision']
                    with battle.lock:
                        source_id=battle.battle_id
                        if data.get('expected_battle_id') is not None and data['expected_battle_id']!=source_id:
                            raise ValueError('当前战场已被其他页面更新，未载入旧草稿。请重新读取当前配置。')
                    result=editor.create(data['scenario'],source_battle_id=source_id)
                    editor.source_configuration_revision=configuration_revision
                elif path=='/api/editor/sync':
                    from editor_configuration_sync import save_configuration
                    if not data.get('battle_id'):raise ValueError('Editor session is required')
                    with configurations.lock:
                        revision=getattr(editor,'source_configuration_revision',None)
                        if revision is not None:configurations.check_revision(revision)
                        result=save_configuration(editor,configurations,data['battle_id'])
                        editor.source_configuration_revision=result['revision']
                elif path=='/api/editor/input/bind':result=editor.bind_pointer(data)
                elif path=='/api/editor/input/reset':result=editor.reset_pointer(data)
                elif path=='/api/editor/touch':result=editor.touch(data)
                elif path=='/api/editor/camera':
                    with editor.lock:
                        if data.get('battle_id') is not None and data['battle_id']!=editor.scene.battle_id:raise ValueError('Editor session changed; reload the intended layout')
                        editor.scene.camera(data);result=editor.state()
                elif path=='/api/editor/video/keyframe':
                    editor.scene.video.keyframe();result={'requested':True}
                else:raise ValueError('Unknown editor endpoint')
            elif path == '/api/layout-library/import':
                from layout_library import import_layout
                result=import_layout(data['scenario'], value=data.get('layout'), entry_id=data.get('entry_id'))
            elif path == '/api/configuration/save':
                result=configurations.save(data['scenario'],data.get('expected_revision'))
            elif path == '/api/configuration/check':
                from defense_configuration import inspect
                result = inspect(validate_scenario(data['scenario']))
            elif path == '/api/configuration/edit':
                from defense_configuration import edit
                result = edit(validate_scenario(data['scenario']), data['operation'])
            elif path in ('/api/draft-context', '/api/army-plan/compile'):
                from coc_battle.draft_context import build_draft_context
                source = data.get('scenario')
                if source is None:
                    with battle.lock:
                        if battle.env is None or battle.error:
                            raise ValueError(battle.error or 'Battle is not ready')
                        # The builder/compiler deep-copy their public output;
                        # current scenarios are replaced, not edited in place.
                        source = battle.env.scenario
                if path == '/api/draft-context':
                    result = build_draft_context(source, data.get('attack_options'), scouting=data.get('scouting'))
                else:
                    from coc_battle.army_plan import compile_army_plan
                    if 'attack_options' not in data:
                        raise ValueError('Compilation requires explicit attack_options')
                    result = {'visibility': 'environment-truth',
                              'scenario': compile_army_plan(source, data['attack_options'], data['army_plan'])}
            elif path == '/api/create':
                if data.get('check_defense_bounds') or data.get('persist_configuration'):
                    from defense_configuration import inspect
                    checked = inspect(validate_scenario(data['scenario']))
                    if checked['issues']:
                        raise ValueError('; '.join(i['message'] for i in checked['issues']))
                with configurations.lock:
                    if data.get('persist_configuration'):
                        configurations.check_revision(data.get('expected_configuration_revision'))
                    with battle.lock:
                        if data.get('expected_battle_id') is not None and data['expected_battle_id']!=battle.battle_id:
                            raise ValueError('当前战场已被其他页面更新，未覆盖新战场。请重新读取当前配置。')
                        result = battle.create(data['scenario'])
                    if data.get('persist_configuration'):
                        configurations.save(data['scenario'],data['expected_configuration_revision'])
            elif path == '/api/camera':
                result = battle.camera(data)
            elif path == '/api/touch':
                result = battle.touch(data)
            elif path == '/api/touch-batch':
                result = battle.touch_batch(data)
            elif path == '/api/play':
                result = battle.set_playing(data)
            elif path == '/api/enqueue':
                result = battle.enqueue(data['actions'])
            elif path == '/api/video/keyframe':
                battle.video.keyframe()
                result = {'requested': True}
            elif path == '/api/advance':
                result = battle.advance(data)
            elif path == '/api/export/frame':
                result = battle.export_frame(data)
            else:
                self.respond(404, {'error': 'Unknown endpoint'})
                return
            if data.get('image'):
                result['image'] = base64.b64encode(battle.jpeg).decode('ascii')
            if data.get('view_only') and isinstance(result, dict):
                result = dict(result)
                if isinstance(result.get('frame'), dict):
                    result['frame'] = {k:v for k,v in result['frame'].items() if k != 'entities'}
            self.respond(200, result)
        except Exception as exc:
            self.respond(400, {'error': str(exc)})


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    baseline = json.loads((OUT/'th11-comprehensive.json').read_text()) if (OUT/'th11-comprehensive.json').exists() else json.loads((OUT / 'matrix/manifest.json').read_text())['cases'][0]
    if (OUT/'th11-original-controls.json').exists():
        baseline = json.loads((OUT/'th11-original-controls.json').read_text())
    baseline['battle_mode'] = 'direct'
    # Validate the default layout using the same input schema as custom battles.
    if 'layout' not in baseline:
        from probe_first_battle import SCENARIO
        baseline['layout'] = SCENARIO
    if (OUT/'th11-original-controls.json').exists():
        from level_configuration import input_policy
        baseline=input_policy(baseline)
        baseline.update(id='th11-input-levels',title='11本按输入等级（自由配队与布阵）')
    baseline = configurations.read(baseline)['scenario']
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, directory=str(ROOT / 'visualization')))
    battle.loading = {'active':True, 'stage':'starting_android_process', 'started':time.time()}
    def initialize():
        try:
            battle.create(baseline)
        except Exception as exc:
            # Keep the page/progress endpoint available for diagnosis and retry.
            print(f'Initial battle failed: {exc}', file=sys.stderr, flush=True)
    threading.Thread(target=initialize, daemon=True).start()
    print(f'Original native battle: http://127.0.0.1:{args.port}/', flush=True)
    try:
        server.serve_forever()
    finally:
        battle.stop()


if __name__ == '__main__':
    main()
