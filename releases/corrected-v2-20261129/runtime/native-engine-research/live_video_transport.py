"""Bounded, low-latency video transport of original JPEG GPU captures.

Only presentation frames are compressed/coalesced. Native per-tick AI archives
never enter this module. VP8 works with open Chromium WebCodecs as well as
Chrome; the original JPEG stream remains an explicit fallback.
"""
from collections import deque
from fractions import Fraction
import json
import struct
import threading
import time


def packet_bytes(metadata, payload):
    header = json.dumps(metadata, separators=(',', ':')).encode()
    return b'COCF'+struct.pack('<II', len(header), len(payload))+header+payload


class VideoSession:
    def __init__(self):
        self.condition = threading.Condition()
        self.queue = deque()
        self.need_keyframe = True
        self.closed = False


class LiveVideo:
    def __init__(self):
        self.condition = threading.Condition()
        self.sessions = set()
        self.latest = None
        self.pending = None
        self.force_keyframe = False
        self.thread = None
        self.metrics = {'codec': 'vp8', 'encoded_frames': 0, 'source_coalesced': 0,
                        'jpeg_bytes': 0, 'video_bytes': 0, 'encode_ms': 0, 'error': None}

    def publish(self, jpeg, metadata):
        with self.condition:
            self.latest = (jpeg, metadata)
            if self.sessions:
                if self.pending is not None:
                    self.metrics['source_coalesced'] += 1
                self.pending = self.latest
                self.condition.notify()

    def subscribe(self):
        session = VideoSession()
        with self.condition:
            self.sessions.add(session)
            self.force_keyframe = True
            self.pending = self.latest
            if self.thread is None:
                self.thread = threading.Thread(target=self.run, daemon=True, name='original-gpu-video')
                self.thread.start()
            self.condition.notify()
        return session

    def unsubscribe(self, session):
        with self.condition:
            self.sessions.discard(session)
        with session.condition:
            session.closed = True
            session.condition.notify_all()

    def keyframe(self):
        with self.condition:
            self.force_keyframe = True
            self.pending = self.latest
            self.condition.notify()

    def run(self):
        import av
        decoder = av.CodecContext.create('mjpeg', 'r')
        encoder = None
        episode = None
        metadata_by_timestamp = {}
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending is not None and self.sessions)
                jpeg, metadata = self.pending
                self.pending = None
                force = self.force_keyframe
                self.force_keyframe = False
            try:
                began = time.perf_counter()
                frame = decoder.decode(av.Packet(jpeg))[0]
                if encoder is None:
                    encoder = av.CodecContext.create('libvpx', 'w')
                    encoder.width, encoder.height = frame.width, frame.height
                    encoder.pix_fmt = 'yuv420p'
                    encoder.time_base = Fraction(1, 1_000_000)
                    encoder.framerate = Fraction(60, 1)
                    encoder.thread_count = 4
                    encoder.bit_rate = 4_000_000
                    encoder.gop_size = 600
                    encoder.max_b_frames = 0
                    encoder.options = {'deadline': 'realtime', 'cpu-used': '8',
                                       'lag-in-frames': '0', 'error-resilient': '1', 'crf': '10',
                                       'maxrate': '4000000', 'bufsize': '400000',
                                       'max-intra-rate': '600', 'overshoot-pct': '10'}
                    encoder.open()
                    force = True
                if metadata['battle_id'] != episode:
                    force = True
                    episode = metadata['battle_id']
                frame = frame.reformat(format='yuv420p')
                # MJPEG frames are I pictures. Carrying that flag into a video
                # encoder would force EVERY output to be a keyframe.
                frame.pict_type = av.video.frame.PictureType.I if force else av.video.frame.PictureType.NONE
                timestamp = time.monotonic_ns()//1000
                frame.pts, frame.time_base = timestamp, Fraction(1, 1_000_000)
                metadata_by_timestamp[timestamp] = metadata
                for packet in encoder.encode(frame):
                    payload = bytes(packet)
                    info = dict(metadata_by_timestamp.pop(packet.pts), codec='vp8',
                                timestamp=packet.pts, keyframe=packet.is_keyframe,
                                width=encoder.width, height=encoder.height)
                    data = packet_bytes(info, payload)
                    with self.condition:
                        sessions = list(self.sessions)
                    for session in sessions:
                        with session.condition:
                            if len(session.queue) >= 32:
                                # A video prediction chain cannot silently drop
                                # arbitrary P frames. Restart that client at IDR.
                                session.queue.clear()
                                session.need_keyframe = True
                                with self.condition:
                                    self.force_keyframe = True
                            if session.need_keyframe and not packet.is_keyframe:
                                continue
                            session.need_keyframe = False
                            session.queue.append(data)
                            session.condition.notify()
                    self.metrics['encoded_frames'] += 1
                    self.metrics['jpeg_bytes'] += len(jpeg)
                    self.metrics['video_bytes'] += len(payload)
                self.metrics['encode_ms'] = round((time.perf_counter()-began)*1000, 2)
                self.metrics['error'] = None
            except Exception as exc:
                self.metrics['error'] = str(exc)
                for session in list(self.sessions):
                    with session.condition:
                        session.closed = True
                        session.condition.notify_all()
