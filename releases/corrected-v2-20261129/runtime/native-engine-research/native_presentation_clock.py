"""Float32 frame timing recovered from pinned libg 18.647.5.

Scene::update at bf7be0/bf7ce8 supplies clamped elapsed to the fixed-step
scheduler, and unclamped speed-scaled elapsed to the visual managers.
The scheduler bf8cf8..bf8e8c accumulates, truncates at the recovered reciprocal,
and subtracts the recovered negative step once per executed native tick.
"""
import math
import struct


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


class NativePresentationClock:
    def __init__(self, *, frame_seconds, logic_frame_cap, ticks_per_second,
                 negative_tick_seconds, speed=1, accumulator=0.0):
        self.frame_seconds = f32(frame_seconds)
        self.logic_frame_cap = f32(logic_frame_cap)
        self.ticks_per_second = f32(ticks_per_second)
        self.negative_tick_seconds = f32(negative_tick_seconds)
        self.speed = f32(speed)
        self.accumulator = f32(accumulator)

    def begin(self, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Frame elapsed must be finite and nonnegative')
        real = f32(elapsed)
        logic = f32(self.speed * min(self.logic_frame_cap, real))
        self.accumulator = f32(self.accumulator + logic)
        ticks = max(0, int(f32(self.accumulator * self.ticks_per_second)))
        return dict(ticks=ticks, real=real, simulation=f32(self.speed * real))

    def commit(self, ticks):
        for _ in range(ticks):
            self.accumulator = f32(self.accumulator + self.negative_tick_seconds)
