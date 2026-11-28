"""Bound cyclic collection to completed batches, outside GPU request handling.

Reference counting remains active. Cycles are collected explicitly after each
finite batch; callers restore the previous automatic-GC state on exit.
"""
import gc
import time


class BatchGarbageCollector:
    def __enter__(self):
        self.was_enabled=gc.isenabled()
        if self.was_enabled:gc.disable()
        return self

    def collect(self):
        if not self.was_enabled:return dict(seconds=0.,collected=0)
        began=time.perf_counter()
        count=gc.collect()
        return dict(seconds=time.perf_counter()-began,collected=count)

    def __exit__(self,*exc):
        if self.was_enabled:gc.enable()
