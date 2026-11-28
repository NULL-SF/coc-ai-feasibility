"""Original font engines and TTF resources; no host glyph drawing.

Application atlas-size policy is recovered from 0xbff7f0. Its resource collector
is not required when using the whole synchronous native resource load entry.
"""
import struct
from original_scene_resources import preload_resource


def initialize_fonts(r):
    r.call(0x10ed090)
    r.call(0x1094a00)
    context = r.read64(r.base + 0x195f360)
    capabilities = r.read64(r.read64(context) + 0x88)
    texture_limit = r.call(capabilities - r.base, context, 1)
    globals_data = r.call(0xe88b50)
    memory_threshold = struct.unpack('<i', r.mem_read(globals_data + 0x6a0, 4))[0]
    memory_mb = r.call(0x12cff90)
    size = 4096 if texture_limit >= 4096 and memory_threshold > 0 and memory_mb >= memory_threshold else 2048
    r.call(0x10998e0, size, size)
    paths = ['font/CCBackBeat-Light_5.ttf', 'font/Supercell-Magic_5.ttf']
    for path in paths:
        preload_resource(r, path)
    return {'font_engines': ['0x10ed090', '0x1094a00'],
            'atlas_entry': '0x10998e0', 'size_policy_source': '0xbff7f0',
            'whole_bff7f0_called': False, 'atlas_size': size,
            'actual_max_texture_size': texture_limit, 'memory_threshold_mb': memory_threshold,
            'actual_device_memory_mb': memory_mb, 'original_ttf_files': paths,
            'host_draws_glyphs': False}
