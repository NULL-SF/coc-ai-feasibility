"""Keep one ART attachment and its original graphics context alive for research.

Run with python -i and retain the returned runtime while investigating. All
native calls share the same persistent RPC script; no engine instruction hooks
or replacement game functions are installed here. An explicit Android OS music
query adapter is retained for the offscreen audio boundary.
"""
import json
import os
import sys
import time
import struct
from android_art_bridge import ArtNativeRuntime
from engine_runtime import ROOT, OUT


def bootstrap(pid, window, progress=None, *, report_path=None):
    report_path = OUT / 'native-scene-session.json' if report_path is None else report_path
    r = ArtNativeRuntime(pid)
    report = {'pid': pid, 'module': r.info, 'events': [],
              'platform_adaptations': ['component ApplicationUtilBase OS queries',
                                       'component ThermalMonitor JNI OS telemetry adapter; real Android thermal status, no Activity prediction jobs',
                                       'isolated file-backed component settings and locale query',
                                       'offscreen keepScreenOn has no Activity window',
                                       'optional Zendesk reports initialization failure',
                                       'optional Helpshift is unavailable and sends no messages',
                                       'original inline scene owner wiring reproduced with recorded source addresses',
                                       'original POSIX backend and extracted APK assets'],
              'official_client_equivalence_verified': False}
    def event(name, **fields):
        report['events'].append(dict(stage=name, **fields))
        report_path.write_text(json.dumps(report, indent=2))
        print(name, fields, flush=True)
        if progress:
            progress(name)
    try:
        start = r.read64(r.base + 0x195ce60)
        delay = max(0, 17 - (int(time.time()) - start))
        if delay:
            event('waiting_for_original_rng_clock', seconds=delay)
            time.sleep(delay)
        app = r.call(0x63eed0)
        event('original_application_constructed', pointer=hex(app))
        # This attachment is deliberately persistent. Refresh its host metadata
        # before the normal initializer checks elapsed time; no game clock or
        # seed is modified, and the actual initial wait above is retained.
        r.info['unix_seconds'] = int(time.time())
        import initialize_android_engine as initialization
        previous = initialization.AndroidNativeRuntime
        argv = sys.argv
        initialization_output = ROOT / f'android-runtime/art-engine-initialization-{pid}.json'
        try:
            initialization.AndroidNativeRuntime = lambda _, **kwargs: r
            sys.argv = ['init', str(pid), '--output', str(initialization_output)]
            initialization.main()
        finally:
            initialization.AndroidNativeRuntime = previous
            sys.argv = argv
        state = json.loads(initialization_output.read_text())
        if state['stage'] != 'ready':
            raise RuntimeError(state['error'])
        event('original_battle_resources_ready')
        shared = r.alloc(16)
        parameters = r.alloc(0x80)
        r.mem_write(parameters, (24).to_bytes(4, 'little') + (8).to_bytes(4, 'little'))
        r.mem_write(parameters + 0x10, b'\x02')
        r.call(0x11ca5b0, shared, parameters, int(window, 16))
        from register_original_shaders import register
        register(r)
        r.call(0x10f6960, 0)
        # Native screen-size setters are normal Android surface inputs.
        r.call(0x12dca30, 1280)
        r.call(0x12dca40, 720)
        # Original application startup 0x6401e6 registers 3D shader features
        # before constructing the mesh/pipeline cache at 0x6401f8. Without this
        # registry SKINNED/INSTANCING masks resolve to zero and skinned meshes
        # incorrectly select the static shader (whose model matrix is unused
        # and therefore zero in the actual skinned-object uniform data).
        r.call(0x6581f0)
        event('original_3d_shader_features_ready', entry='0x6581f0', caller='0x6401e6')
        mesh_cache = r.alloc(0x90)
        r.call(0x6736f0, mesh_cache)
        event('original_gles_and_stage_ready')
        facade = r.alloc(0x90)
        r.call(0xc4e450, facade)
        loader = r.alloc(8)
        r.call(0x10a00a0, loader)
        asset_root=os.environ.get('COC_COMPONENT_ASSET_ROOT', '/data/local/tmp/coc-native/assets/').rstrip('/').encode()+b'/\0'
        r.call(0x109d0e0, loader, r.put(asset_root), r.put(b'\0\0'))
        event('original_asset_loader_ready', pointer=hex(loader))
        # Original inline factory assembly at 0x6402c0..0x6402e2: the game's
        # Material factory overrides generic GLTF property/texture names.
        # Its eight-byte object has only the original vtable; ownership moves
        # through the complete original ResourceManager registration entry.
        material_factory = r.alloc(8)
        r.write64(material_factory, r.base + 0x17d48f0)
        material_owner = r.alloc(8)
        r.write64(material_owner, material_factory)
        r.call(0x109c720, material_owner)
        event('original_material_factory_ready', entry='0x109c720',
              inline_source='0x6402c0..0x6402e2', vtable='0x17d48f0')
        # Original typed asset registry (SCW/GLB, SCTX and dependencies) and
        # application asset database setup must precede any hero-model lookup.
        # Registering only CSV/packed types leaves the SCDB importer silently
        # skipping unregistered asset types and caches empty hero model assets.
        r.call(0x12e4180)
        r.call(0x640ba0, app)
        event('original_typed_asset_database_ready', registry='0x12e4180',
              setup='0x640ba0', database='assets.scdb')
        # Application's whole runtime-effect asset owner constructor, observed
        # at 641f35..641f44 (size 0x28, mode 0). Hero/advanced-defense effects
        # resolve through 665650 -> 7e8810 and require this original owner.
        runtime_effects = r.alloc(0x28)
        r.call(0x7e7b20, runtime_effects, 0)
        event('original_runtime_effect_assets_ready', pointer=hex(runtime_effects))
        # Whole original startup constructors required by visual object creation.
        for name, size, entry in [('view_state', 0x78, 0xbfdbb0),
                                  ('chronos_owner', 0x10, 0x799d80),
                                  ('scene_preferences', 0x24, 0xc674d0)]:
            owner = r.alloc(size)
            r.call(entry, owner)
            event('original_' + name + '_ready', pointer=hex(owner))
        from original_scene_resources import preload_swf
        for path in ['sc/ui.sc', 'sc/overlay.sc', 'sc/hud.sc', 'sc/buildings.sc',
                     'sc/characters.sc', 'sc/health_bar.sc', 'sc/chr_barbarian.sc']:
            swf = preload_swf(r, path)
            event('original_swf_ready', path=path, pointer=hex(swf))
        locale_table = r.call(0xe87590, 1)
        locale = r.read64(r.read64(locale_table + 8))
        if r.string_value(locale + 8) != b'EN':
            raise RuntimeError('Expected original EN locale record')
        r.call(0xaa8550, locale)
        event('original_locale_selected', locale='EN', pointer=hex(locale))
        from original_fonts import initialize_fonts
        event('original_fonts_ready', **initialize_fonts(r))
        # Original application startup 0x640572..0x640579. The result
        # screen requests original sounds through the audio singleton even
        # in an offscreen host; leaving it absent faults in 0xc78380.
        music_adapter=r.session.create_script(r"""
const base=Process.getModuleByName('libg.so').base;
const query=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('component_is_playing_user_music'),'int',[]);
const callback=new NativeCallback(()=>{const active=query();if(active<0)throw Error('Android music state unavailable');return active;},'bool',[]);
// Only Android AudioManager.isMusicActive, never a combat/render function.
Interceptor.replace(base.add(0x13786d0),callback);
""")
        music_adapter.load()
        r.component_music_adapter=music_adapter
        report['platform_adaptations'].append('GameApp isPlayingUserMusic OS bridge uses real Android AudioManager.isMusicActive in offscreen host')
        r.call(0x12c4570, 0, 0x800)
        event('original_audio_owner_ready', entry='0x12c4570', caller='0x640579')
        # This small owner has only an inline constructor at 0x6407ea..0x64083e.
        # Reproduce its empty container and real mutex initialization exactly;
        # this is startup graph assembly, not a replacement game algorithm.
        registry = r.alloc(0x68)
        r.call(0x122a9e0, registry + 8)
        r.mem_write(registry + 0x58, struct.pack('<f', 1.0))
        r.write64(r.base + 0x194b510, registry)
        event('original_inline_registry_initialized', source='0x6407ea..0x64083e', pointer=hex(registry))
        root = r.alloc(0x3c0)
        r.call(0x1096230, root)
        r.write64(app + 0x100, root)  # Original startup assignment 0x6406f7.
        stage = r.read64(r.base + 0x195c078)
        for offset in (0x120, 0x128, 0x130):
            layer = r.alloc(0x80)
            r.call(0x10f2500, layer, 1)
            r.write64(app + offset, layer)
            r.mem_write(layer + 0x48, b'\x01')
            r.call(0x10f8990, stage, layer)
        controller = r.alloc(0x1a8)
        r.call(0xc034b0, controller, root)
        support = r.alloc(0x20)
        r.call(0x855450, support)
        for name, size, entry in [('placement_ui', 0x70, 0xc18990),
                                  ('tutorial_owner', 0x118, 0x78b9b0),
                                  ('scene_account_owner', 0x40, 0xc85490),
                                  ('overlay_state', 0x90, 0x9164f0)]:
            owner = r.alloc(size)
            r.call(entry, owner)
            event('original_' + name + '_ready', pointer=hex(owner))
        event('original_scene_owner_graph_ready', root=hex(root), controller=hex(controller),
              inline_wiring_source='0x640590..0x64062b,0x6406f7')
        r.call(0x7f4dd0)
        r.call(0x7f1da0)
        event('original_animation_state_registries_ready')
        transport = r.alloc(0x50)
        r.call(0x7b33c0, transport, r.put(b'/data/local/tmp/coc-native/\0'))
        event('original_transport_owner_ready', pointer=hex(transport),
              network='guest outbound blocked; no network update loop or account')
        game = r.alloc(0x340)
        event('entering_original_visual_gamemode_constructor', pointer=hex(game))
        r.call(0xbf0390, game)
        event('original_visual_gamemode_constructed', pointer=hex(game),
              logic_mode=hex(r.read64(game + 0x160)))
    except Exception as exc:
        event('error', message=str(exc))
    return r, report
