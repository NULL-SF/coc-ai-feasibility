"""Private instruction runtime for recovered x86_64 game code.

Models memory/allocator and narrow C/C++ runtime services, never gameplay.
Unknown imports and fatal diagnostics fail closed. No host dlopen/syscalls.
"""
import collections
import ctypes
import math
import pathlib
import re
import struct
import time

from elftools.elf.elffile import ELFFile
from unicorn import Uc, UcError, UC_ARCH_X86, UC_MODE_64, UC_HOOK_CODE, UC_HOOK_MEM_INVALID, UC_QUERY_TIMEOUT
from unicorn.x86_const import *

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / 'native-engine-research/international-18.647.5'
BASE, STUB, TLS, STOP, STACK, HEAP = 0x10000000, 0x70000000, 0x71000000, 0x73000000, 0x80000000, 0x40000000
ARG_REGS = [UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX, UC_X86_REG_RCX, UC_X86_REG_R8, UC_X86_REG_R9]


class EngineRuntime:
    def __init__(self):
        self.uc = Uc(UC_ARCH_X86, UC_MODE_64)
        data = (OUT / 'libg-init-memory.bin').read_bytes()
        self.uc.mem_map(BASE, (len(data) + 4095) & ~4095)
        self.uc.mem_write(BASE, data)
        for address, size in [(STUB, 0x10000), (TLS, 0x10000), (STOP, 0x1000),
                              (STACK - 0x200000, 0x200000), (HEAP, 0x20000000)]:
            self.uc.mem_map(address, size)
        self.uc.reg_write(UC_X86_REG_FS_BASE, TLS)
        self.write64(TLS + 0x28, 0x123456789abcdef0)
        self.cursor = HEAP
        self.allocations = {}
        self.free_blocks = collections.defaultdict(list)
        self.events = []
        self.import_counts = collections.Counter()
        self.error = None
        self.symbols = {}
        self.overrides = {}
        self.locks = {}
        self.once_continuations = {}
        self.c_locale = None
        self.environment = {}  # Private process environment; host values are never inherited.
        self.readonly_strings = {}
        self.epoch = 1767225600  # Explicit fixed process clock; battle time advances through LogicTime.
        path = ROOT / 'apk-samples/extracted/international-18.647.5/lib/x86_64/libg.so'
        with path.open('rb') as stream:
            elf = ELFFile(stream)
            loads = [dict(s.header) for s in elf.iter_segments() if s['p_type'] == 'PT_LOAD']
            dynamic = next(s for s in elf.iter_segments() if s['p_type'] == 'PT_DYNAMIC')
            tags = {t.entry.d_tag: t.entry.get('d_ptr', t.entry.get('d_val')) for t in dynamic.iter_tags()}
            raw = path.read_bytes()
            def off(va):
                s = next(s for s in loads if s['p_vaddr'] <= va < s['p_vaddr'] + s['p_filesz'])
                return s['p_offset'] + va - s['p_vaddr']
            for table, length in [('DT_RELA', 'DT_RELASZ'), ('DT_JMPREL', 'DT_PLTRELSZ')]:
                for pos in range(off(tags[table]), off(tags[table]) + tags[length], 24):
                    dest, info, addend = struct.unpack_from('<QQq', raw, pos)
                    idx = info >> 32
                    if not idx:
                        continue
                    name, _, _, section, _, _ = struct.unpack_from('<IBBHQQ', raw, off(tags['DT_SYMTAB']) + idx * 24)
                    if not section:
                        begin = off(tags['DT_STRTAB']) + name
                        self.symbols[STUB + idx * 16] = raw[begin:raw.index(b'\0', begin)].decode()
            self.init_array = [struct.unpack_from('<Q', data, tags['DT_INIT_ARRAY'] + i)[0] - BASE
                               for i in range(0, tags['DT_INIT_ARRAYSZ'], 8)]
        for pointer in self.symbols:
            self.uc.mem_write(pointer, b'\xc3')
        self.uc.hook_add(UC_HOOK_CODE, self._external, begin=STUB, end=STUB + 0xffff)
        self.uc.hook_add(UC_HOOK_MEM_INVALID, self._invalid)
        self.uc.hook_add(UC_HOOK_CODE, self._assertion, begin=BASE + 0x12cb850, end=BASE + 0x12cb850)
        for offset in (0x1136540, 0x1136570):
            self.uc.hook_add(UC_HOOK_CODE, self._fatal, begin=BASE + offset, end=BASE + offset)
        # DEX QuagoManager.setKeyValue(String,String) only forwards SDK metadata
        # when initialized. Keep that Android telemetry boundary local/offline.
        self.uc.hook_add(UC_HOOK_CODE, self._quago_metadata,
                         begin=BASE + 0x12dc9c0, end=BASE + 0x12dc9c0)

    def _quago_metadata(self, uc, address, size, user_data):
        self.events.append({'quago_metadata': [
            self.cstring(uc.reg_read(reg)).decode(errors='replace')
            for reg in (UC_X86_REG_RDI, UC_X86_REG_RSI)]})
        sp = uc.reg_read(UC_X86_REG_RSP)
        uc.reg_write(UC_X86_REG_RIP, self.read64(sp))
        uc.reg_write(UC_X86_REG_RSP, sp + 8)

    def write64(self, pointer, value):
        self.uc.mem_write(pointer, struct.pack('<Q', value & 0xffffffffffffffff))

    def read64(self, pointer):
        return struct.unpack('<Q', self.uc.mem_read(pointer, 8))[0]

    def alloc(self, size, alignment=16):
        if size < 0 or size > 0x2000000 or self.cursor + max(size, 16) > HEAP + 0x20000000:
            raise ValueError(f'allocator bound: {size}')
        rounded = (max(size, 16) + 15) & ~15
        candidates = self.free_blocks[rounded]
        chosen = next((i for i in range(len(candidates) - 1, -1, -1) if candidates[i] % alignment == 0), None)
        if chosen is not None:
            pointer = candidates.pop(chosen)
        else:
            self.cursor = (self.cursor + alignment - 1) & ~(alignment - 1)
            pointer = self.cursor
            self.cursor += rounded
        self.allocations[pointer] = size
        # Fresh Unicorn pages are zeroed; callers must not rely on this as malloc semantics.
        return pointer

    def cstring(self, pointer, limit=1_000_000):
        if BASE <= pointer < BASE + 0x353508 and pointer in self.readonly_strings:
            return self.readonly_strings[pointer]
        data = bytearray()
        while len(data) < limit:
            chunk = bytes(self.uc.mem_read(pointer + len(data), min(256, limit - len(data))))
            if b'\0' in chunk:
                value = bytes(data) + chunk.split(b'\0', 1)[0]
                if BASE <= pointer < BASE + 0x353508:
                    self.readonly_strings[pointer] = value
                return value
            data.extend(chunk)
        raise ValueError('unterminated string')

    def put(self, data):
        pointer = self.alloc(len(data))
        self.uc.mem_write(pointer, data)
        return pointer

    def string(self, value):
        obj = self.alloc(16)
        text = self.put(value.encode() + b'\0')
        self.call(0x12c70e0, obj, text)
        return obj

    def string_value(self, pointer):
        length = struct.unpack('<I', self.uc.mem_read(pointer + 4, 4))[0]
        data = self.read64(pointer + 8) if length >= 8 else pointer + 8
        return bytes(self.uc.mem_read(data, length))

    def parse_json(self, value):
        import json
        text = self.string(json.dumps(value, separators=(',', ':')))
        node = self.call(0x113bc10, text, 0, 100)
        if not node:
            raise ValueError('original JSON parser returned null')
        return node

    def cpp_string_value(self, pointer):
        first = self.uc.mem_read(pointer, 1)[0]
        if first & 1:
            length, data = self.read64(pointer + 8), self.read64(pointer + 16)
        else:
            length, data = first >> 1, pointer + 1
        if length > 0x2000000:
            raise ValueError('C++ string bound')
        return bytes(self.uc.mem_read(data, length))

    def cpp_string_assign(self, pointer, text):
        old = self.read64(pointer + 16) if self.uc.mem_read(pointer, 1)[0] & 1 else None
        if len(text) <= 22:
            self.uc.mem_write(pointer, bytes([len(text) * 2]) + (text + b'\0').ljust(23, b'\0'))
        else:
            capacity = (len(text) + 16) & ~15
            buffer = self.alloc(capacity)
            self.uc.mem_write(buffer, text + b'\0')
            self.uc.mem_write(pointer, struct.pack('<QQQ', capacity | 1, len(text), buffer))
        if old in self.allocations:
            released = self.allocations.pop(old)
            self.free_blocks[(max(released, 16) + 15) & ~15].append(old)

    def json_value(self, node):
        import json
        builder = self.alloc(16)
        self.call(0x12ca1d0, builder)
        method = self.read64(self.read64(node) + 24) - BASE
        self.call(method, node, builder, instructions=100_000_000, seconds=10)
        size = struct.unpack('<I', self.uc.mem_read(builder, 4))[0] - 1
        text = bytes(self.uc.mem_read(self.read64(builder + 8), size))
        return json.loads(text)

    def _invalid(self, uc, access, address, size, value, user):
        self.error = {'kind': 'invalid_memory', 'access': access, 'address': hex(address),
                      'pc': hex(uc.reg_read(UC_X86_REG_RIP) - BASE)}
        sp = uc.reg_read(UC_X86_REG_RSP)
        candidates = []
        for offset in range(0, min(4096, STACK - sp), 8):
            pointer = self.read64(sp + offset)
            if BASE + 0x63d480 <= pointer < BASE + 0x17d0000:
                if self.uc.mem_read(pointer - 5, 1)[0] == 0xe8:
                    candidates.append({'stack_offset': hex(offset), 'return_candidate': hex(pointer - BASE)})
        self.error['possible_direct_call_returns'] = candidates[:24]
        return False

    def _assertion(self, uc, address, size, user):
        expression = self.cstring(uc.reg_read(UC_X86_REG_RDI)).decode('utf-8', 'replace')
        message = self.cstring(uc.reg_read(UC_X86_REG_RDX)).decode('utf-8', 'replace')
        self.error = {'kind': 'original_assertion', 'expression': expression, 'message': message,
                      'caller': hex(self.read64(uc.reg_read(UC_X86_REG_RSP)) - BASE)}
        uc.emu_stop()

    def _fatal(self, uc, address, size, user):
        pointer = uc.reg_read(UC_X86_REG_RDI)
        text = self.string_value(pointer) if address == BASE + 0x1136540 else self.cstring(pointer)
        self.error = {'kind': 'original_error_diagnostic', 'message': text.decode('utf-8', 'replace'),
                      'caller': hex(self.read64(uc.reg_read(UC_X86_REG_RSP)) - BASE)}
        uc.emu_stop()

    def _external(self, uc, address, size, user):
        if address in self.once_continuations:
            flag, return_pc = self.once_continuations.pop(address)
            self.write64(flag, 0xffffffffffffffff)
            uc.reg_write(UC_X86_REG_RIP, return_pc)
            return
        name = self.symbols.get(address, '?')
        self.import_counts[name] += 1
        args = [uc.reg_read(r) for r in ARG_REGS]
        a, b, c = args[:3]
        try:
            if name in self.overrides:
                value = self.overrides[name](*args)
            elif name == '_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6insertEmPKcm':
                old = self.cpp_string_value(a)
                if b > len(old) or args[3] > 0x2000000:
                    raise ValueError('C++ string insert bound')
                text = bytes(uc.mem_read(c, args[3]))
                self.cpp_string_assign(a, old[:b] + text + old[b:])
                value = a
            elif name == '_ZNSt6__ndk112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEE6appendEPKcm':
                if c > 0x2000000:
                    raise ValueError('C++ string append bound')
                self.cpp_string_assign(a, self.cpp_string_value(a) + bytes(uc.mem_read(b, c)))
                value = a
            elif name in ('malloc', '_Znwm', '_Znam', '_ZnwmRKSt9nothrow_t', '_ZnamRKSt9nothrow_t'):
                value = self.alloc(a)
            elif name == 'calloc':
                value = self.alloc(a * b)
                uc.mem_write(value, b'\0' * (a * b))
            elif name == 'posix_memalign':
                if b < 8 or b > 0x1000000 or b & (b - 1):
                    value = 22
                else:
                    self.write64(a, self.alloc(c, max(16, b)))
                    value = 0
            elif name == 'realloc':
                value = self.alloc(b)
                if a:
                    uc.mem_write(value, bytes(uc.mem_read(a, min(b, self.allocations[a]))))
            elif name in ('free', '_ZdlPv', '_ZdaPv', '_ZdlPvm', '_ZdaPvm'):
                if a and a in self.allocations:
                    released = self.allocations.pop(a)
                    self.free_blocks[(max(released, 16) + 15) & ~15].append(a)
                value = 0
            elif name in ('memcpy', 'memmove', '__memcpy_chk', '__memmove_chk'):
                if c > 0x2000000:
                    raise ValueError('copy bound')
                uc.mem_write(a, bytes(uc.mem_read(b, c)))
                value = a
            elif name in ('memset', '__memset_chk'):
                if c > 0x2000000:
                    raise ValueError('set bound')
                uc.mem_write(a, bytes([b & 255]) * c)
                value = a
            elif name in ('strlen', '__strlen_chk'):
                value = len(self.cstring(a))
            elif name == 'setlocale':
                if b and self.cstring(b) not in (b'C', b'POSIX'):
                    raise ValueError('only explicit C/POSIX locale is modeled')
                if self.c_locale is None:
                    self.c_locale = self.put(b'C\0')
                value = self.c_locale
            elif name == 'getenv':
                key = self.cstring(a).decode('ascii')
                text = self.environment.get(key)
                value = self.put(text.encode() + b'\0') if text is not None else 0
            elif name == 'time':
                value = self.epoch
                if a:
                    self.write64(a, value)
            elif name == 'strnlen':
                if b > 0x2000000:
                    raise ValueError('string length bound')
                value = len(bytes(uc.mem_read(a, b)).split(b'\0', 1)[0])
            elif name in ('strcpy', 'stpcpy', '__strcpy_chk'):
                text = self.cstring(b)
                uc.mem_write(a, text + b'\0')
                value = a + len(text) if name == 'stpcpy' else a
            elif name in ('strncpy', '__strncpy_chk', '__strncpy_chk2'):
                if c > 0x2000000 or (name != 'strncpy' and c > args[3]):
                    raise ValueError('bounded string copy overflow')
                text = bytes(uc.mem_read(b, c)).split(b'\0', 1)[0]
                uc.mem_write(a, text.ljust(c, b'\0'))
                value = a
            elif name == 'memchr':
                index = bytes(uc.mem_read(a, c)).find(bytes([b & 255]))
                value = a + index if index >= 0 else 0
            elif name in ('strchr', 'strrchr'):
                text = self.cstring(a) + b'\0'
                index = text.find(bytes([b & 255])) if name == 'strchr' else text.rfind(bytes([b & 255]))
                value = a + index if index >= 0 else 0
            elif name == 'memcmp':
                x, y = bytes(uc.mem_read(a, c)), bytes(uc.mem_read(b, c))
                value = (x > y) - (x < y)
            elif name == 'sincosf':
                # Host mathematical model; final fidelity still needs reference traces.
                raw = uc.reg_read(UC_X86_REG_XMM0) & 0xffffffff
                angle = struct.unpack('<f', struct.pack('<I', raw))[0]
                uc.mem_write(a, struct.pack('<f', math.sin(angle)))
                uc.mem_write(b, struct.pack('<f', math.cos(angle)))
                value = 0
            elif name in ('strcmp', 'strncmp', 'strcasecmp', 'strncasecmp'):
                if name in ('strncmp', 'strncasecmp'):
                    if c > 1_000_000:
                        raise ValueError('comparison bound')
                    x, y = (bytes(uc.mem_read(ptr, c)).split(b'\0', 1)[0] for ptr in (a, b))
                else:
                    x, y = self.cstring(a), self.cstring(b)
                if name in ('strcasecmp', 'strncasecmp'):
                    x, y = x.lower(), y.lower()
                value = (x > y) - (x < y)
            elif name in ('strtol', 'strtoll', 'strtoul', 'strtoull', 'atoi', 'atoll'):
                text = ctypes.create_string_buffer(self.cstring(a))
                end = ctypes.c_void_p()
                function = getattr(ctypes.CDLL(None), name)
                function.restype = ctypes.c_uint64 if name in ('strtoul', 'strtoull') else ctypes.c_int64
                if name in ('atoi', 'atoll'):
                    value = function(ctypes.cast(text, ctypes.c_char_p))
                else:
                    value = function(ctypes.cast(text, ctypes.c_char_p), ctypes.byref(end), ctypes.c_int(c))
                    if b:
                        self.write64(b, a + end.value - ctypes.addressof(text))
            elif name in ('atof', 'strtod', 'strtof'):
                text = ctypes.create_string_buffer(self.cstring(a))
                end = ctypes.c_void_p()
                function = getattr(ctypes.CDLL(None), name)
                function.restype = ctypes.c_float if name == 'strtof' else ctypes.c_double
                if name == 'atof':
                    number = function(ctypes.cast(text, ctypes.c_char_p))
                else:
                    number = function(ctypes.cast(text, ctypes.c_char_p), ctypes.byref(end))
                    if b:
                        self.write64(b, a + end.value - ctypes.addressof(text))
                encoded = struct.pack('<f' if name == 'strtof' else '<d', number)
                uc.reg_write(UC_X86_REG_XMM0, int.from_bytes(encoded, 'little'))
                value = 0
            elif name in ('vsnprintf', '__vsnprintf_chk'):
                destination, capacity = a, b
                fmtptr, vaptr = (args[4], args[5]) if name == '__vsnprintf_chk' else (c, args[3])
                if capacity > 1_000_000:
                    raise ValueError('format capacity bound')
                fmt = self.cstring(fmtptr)
                gp, fp, overflow, save = struct.unpack('<IIQQ', uc.mem_read(vaptr, 24))
                values = []

                def argument(floating=False):
                    nonlocal gp, fp, overflow
                    if floating and fp < 176:
                        pointer = save + fp
                        fp += 16
                    elif not floating and gp < 48:
                        pointer = save + gp
                        gp += 8
                    else:
                        pointer = overflow
                        overflow += 8
                    return bytes(uc.mem_read(pointer, 8))

                for match in re.finditer(rb'%([-+#0 ]*)(\*|\d+)?(?:\.(\*|\d+))?([hljztL]*)([diuoxXfFeEgGaAcspn%])', fmt):
                    kind = match[5]
                    if kind == b'%':
                        continue
                    for field in (match[2], match[3]):
                        if field == b'*':
                            values.append(ctypes.c_int(struct.unpack('<i', argument()[:4])[0]))
                    rawarg = argument(kind in b'fFeEgGaA')
                    integer = struct.unpack('<Q', rawarg)[0]
                    if kind == b's':
                        values.append(ctypes.c_char_p(self.cstring(integer) if integer else b'(null)'))
                    elif kind in b'fFeEgGaA':
                        values.append(ctypes.c_double(struct.unpack('<d', rawarg)[0]))
                    elif kind == b'n':
                        raise ValueError('format writeback unsupported')
                    elif kind == b'p':
                        values.append(ctypes.c_void_p(integer))
                    elif match[4]:
                        values.append(ctypes.c_uint64(integer))
                    else:
                        values.append(ctypes.c_uint32(integer & 0xffffffff))
                buffer = ctypes.create_string_buffer(max(capacity, 1))
                value = ctypes.CDLL(None).snprintf(buffer, ctypes.c_size_t(capacity), ctypes.c_char_p(fmt), *values)
                if capacity:
                    uc.mem_write(destination, buffer.raw[:min(capacity, max(value, 0) + 1)])
                self.events.append({'kind': 'formatted_diagnostic', 'text': buffer.value.decode('utf-8', 'replace')})
            elif name == '_ZNSt6__ndk16__sortIRNS_6__lessIiiEEPiEEvT0_S5_T_':
                if b < a or (b - a) % 4 or b - a > 4_000_000:
                    raise ValueError('integer sort bounds')
                count = (b - a) // 4
                values = sorted(struct.unpack('<' + 'i' * count, uc.mem_read(a, b - a)))
                if values:
                    uc.mem_write(a, struct.pack('<' + 'i' * count, *values))
                value = 0
            elif name == '__cxa_guard_acquire':
                value = int(uc.mem_read(a, 1)[0] == 0)
            elif name == '_ZNSt6__ndk112__next_primeEm':
                if a > 1_000_000:
                    raise ValueError('prime search bound')
                value = max(a, 2)
                while any(value % divisor == 0 for divisor in range(2, math.isqrt(value) + 1)):
                    value += 1
            elif name in ('_ZNSt6__ndk115recursive_mutexC1Ev', '_ZNSt6__ndk15mutexC1Ev',
                          '_ZNSt6__ndk119__shared_mutex_baseC1Ev', 'pthread_mutex_init'):
                self.locks[a] = 0
                value = 0
            elif name in ('_ZNSt6__ndk115recursive_mutex4lockEv', '_ZNSt6__ndk15mutex4lockEv', 'pthread_mutex_lock'):
                self.locks[a] = self.locks.get(a, 0) + 1
                value = 0
            elif name in ('_ZNSt6__ndk115recursive_mutex6unlockEv', '_ZNSt6__ndk15mutex6unlockEv', 'pthread_mutex_unlock'):
                if self.locks.get(a, 0) < 1:
                    raise ValueError('unbalanced single-thread lock')
                self.locks[a] -= 1
                value = 0
            elif name == '__cxa_guard_release':
                uc.mem_write(a, b'\1')
                value = 0
            elif name in ('__cxa_atexit', '__cxa_finalize'):
                # Probe process never unloads the module. No destructor execution requested.
                value = 0
            elif name == '_ZNSt6__ndk111__call_onceERVmPvPFvS2_E':
                if self.read64(a) != 0xffffffffffffffff:
                    if self.read64(a) != 0:
                        raise ValueError('recursive or concurrent call_once')
                    continuation = STUB + 0xc000 + len(self.once_continuations) * 16
                    sp = uc.reg_read(UC_X86_REG_RSP)
                    self.once_continuations[continuation] = (a, self.read64(sp))
                    self.write64(a, 1)
                    self.write64(sp, continuation)
                    uc.reg_write(UC_X86_REG_RDI, b)
                    uc.reg_write(UC_X86_REG_RIP, c)
                    return
                value = 0
            else:
                raise ValueError('unmodeled import')
            uc.reg_write(UC_X86_REG_RAX, value & 0xffffffffffffffff)
        except Exception as exc:
            self.error = {'kind': 'import', 'name': name, 'arguments': [hex(x) for x in args],
                          'error': str(exc), 'caller': hex(self.read64(uc.reg_read(UC_X86_REG_RSP)) - BASE)}
            uc.emu_stop()

    def call(self, offset, *args, instructions=20_000_000, seconds=5, slices=1):
        self.error = None
        began = time.monotonic()
        sp = STACK - 0x108
        self.uc.reg_write(UC_X86_REG_RSP, sp)
        self.write64(sp, STOP)
        for i, value in enumerate(args):
            if i < 6:
                self.uc.reg_write(ARG_REGS[i], value & 0xffffffffffffffff)
            else:
                self.write64(sp + 8 + (i - 6) * 8, value)
        try:
            pc = BASE + offset
            for segment in range(slices):
                self.uc.emu_start(pc, STOP, timeout=seconds * 1_000_000, count=instructions)
                pc = self.uc.reg_read(UC_X86_REG_RIP)
                if self.error or pc == STOP:
                    break
                if slices > 1:
                    print(f'continuing native {offset:#x}, slice {segment + 1}, pc={pc - BASE:#x}', flush=True)
        except UcError as exc:
            if not self.error:
                self.error = {'kind': 'unicorn', 'error': str(exc)}
        pc = self.uc.reg_read(UC_X86_REG_RIP)
        if self.error or pc != STOP:
            raise RuntimeError({'entry': hex(offset), 'pc': hex(pc - BASE),
                'elapsed_seconds': round(time.monotonic() - began, 3),
                'timed_out': bool(self.uc.query(UC_QUERY_TIMEOUT)),
                'failure': self.error or 'instruction/time budget exhausted'})
        return self.uc.reg_read(UC_X86_REG_RAX)

    def initialize_statics(self):
        records = []
        for index, offset in enumerate(self.init_array):
            try:
                self.call(offset)
                records.append({'index': index, 'offset': hex(offset), 'status': 'returned'})
            except Exception as exc:
                records.append({'index': index, 'offset': hex(offset), 'status': 'failed', 'error': str(exc)})
                break
        return records

    def fragment(self, start, end, registers=None, instructions=20_000_000, seconds=5):
        """Execute a bounded original basic-block region with explicit register inputs."""
        self.error = None
        self.uc.reg_write(UC_X86_REG_RSP, STACK - 0x1000)
        for register, value in (registers or {}).items():
            self.uc.reg_write(register, value)
        try:
            self.uc.emu_start(BASE + start, BASE + end, timeout=seconds * 1_000_000, count=instructions)
        except UcError as exc:
            if not self.error:
                self.error = {'kind': 'unicorn', 'error': str(exc)}
        if self.error or self.uc.reg_read(UC_X86_REG_RIP) != BASE + end:
            raise RuntimeError({'fragment': [hex(start), hex(end)], 'failure': self.error or 'budget exhausted'})

    def save(self, prefix, metadata=None):
        import json
        prefix = pathlib.Path(prefix)
        module_size = (OUT / 'libg-init-memory.bin').stat().st_size
        prefix.with_suffix('.module.bin').write_bytes(bytes(self.uc.mem_read(BASE, module_size)))
        prefix.with_suffix('.heap.bin').write_bytes(bytes(self.uc.mem_read(HEAP, self.cursor - HEAP)))
        prefix.with_suffix('.json').write_text(json.dumps({'cursor': self.cursor,
            'allocations': self.allocations, 'locks': self.locks, 'metadata': metadata,
            'imports': dict(self.import_counts), 'free_blocks': self.free_blocks}, separators=(',', ':')))

    def restore(self, prefix):
        import json
        prefix = pathlib.Path(prefix)
        state = json.loads(prefix.with_suffix('.json').read_text())
        self.uc.mem_write(BASE, prefix.with_suffix('.module.bin').read_bytes())
        self.uc.mem_write(HEAP, prefix.with_suffix('.heap.bin').read_bytes())
        self.cursor = state['cursor']
        self.allocations = {int(k): v for k, v in state['allocations'].items()}
        self.locks = {int(k): v for k, v in state['locks'].items()}
        self.free_blocks = collections.defaultdict(list, {int(k): v for k, v in state.get('free_blocks', {}).items()})
        self.import_counts.update(state['imports'])
        return state['metadata']
