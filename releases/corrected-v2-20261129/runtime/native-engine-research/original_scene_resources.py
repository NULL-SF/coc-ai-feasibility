"""Whole original synchronous file/resource loading through ResourceManager."""
import struct


def preload_resource(r, path):
    # Same complete request layout and whole load entry as original 109c7b0.
    # This is a libc++ string, distinct from the game's ScString input type.
    request = r.alloc(0x30)
    raw = path.encode()
    r.call(0x7761f0, request, r.put(raw + b'\0'), len(raw))
    r.mem_write(request + 0x18, struct.pack('<iiiiiB', -1, -1, -1, -1, -1, 0))
    r.call(0x109b300, request)
    wrapper = r.call(0x109ca20, r.put(raw + b'\0'), 0)
    if not wrapper:
        raise RuntimeError(f'Original resource lookup empty after loading {path}')
    return wrapper


def preload_swf(r, path):
    wrapper = preload_resource(r, path)
    swf = r.call(0x115cfc0, wrapper)
    if not swf:
        raise RuntimeError(f'Original SWF result empty for {path}')
    return swf


def preload_cached_swf(r, path):
    """Reuse an original ResourceManager entry, loading only a missing resource."""
    wrapper = r.call(0x109ca20, r.put(path.encode() + b'\0'), 0)
    if wrapper:
        swf = r.call(0x115cfc0, wrapper)
        if swf:
            return swf
    return preload_swf(r, path)
