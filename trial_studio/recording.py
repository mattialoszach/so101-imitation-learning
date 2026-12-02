"""Encode selected Studio camera feeds without blocking the motor owner."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event

import av

TIME_BASE = Fraction(1, 1000)


class CameraRecording:
    def __init__(self, directory, views, fps):
        self.directory = directory
        self.views = views
        self.fps = fps
        self.stem = datetime.now().strftime("camera-%Y%m%d-%H%M%S-%f")
        self.pending = Queue(maxsize=fps)
        self.stopped = Event()
        self.dropped = 0
        encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Camera recording")
        self.result = encoder.submit(self._write)
        encoder.shutdown(wait=False)

    def submit(self, frames, now):
        if (
            self.stopped.is_set()
            or self.result.done()
            or any(view not in frames for view in self.views)
        ):
            return
        try:
            self.pending.put_nowait((now, tuple(frames[view] for view in self.views)))
        except Full:
            self.dropped += 1

    def stop(self):
        self.stopped.set()

    def _write(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        paths = tuple(self.directory / f"{self.stem}-{view}.mp4" for view in self.views)
        with TemporaryDirectory(prefix=".camera-", dir=self.directory) as temporary:
            working_directory = Path(temporary)
            outputs = []
            with ExitStack() as stack:
                while not self.stopped.is_set() or not self.pending.empty():
                    try:
                        stamp, images = self.pending.get(timeout=0.1)
                    except Empty:
                        continue
                    if not outputs:
                        started = stamp
                        outputs = [
                            self._open(stack, working_directory / path.name, image)
                            for path, image in zip(paths, images, strict=True)
                        ]
                    for (video, stream), image in zip(outputs, images, strict=True):
                        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                        frame.pts = round((stamp - started) / TIME_BASE)
                        frame.time_base = TIME_BASE
                        video.mux(stream.encode(frame))
                if not outputs:
                    raise ValueError("No camera frames were recorded.")
                for video, stream in outputs:
                    video.mux(stream.encode())
            for path in paths:
                (working_directory / path.name).replace(path)
        return paths

    def _open(self, stack, path, image):
        video = stack.enter_context(av.open(path, "w"))
        stream = video.add_stream("libx264", self.fps, options={"preset": "ultrafast"})
        stream.height, stream.width = image.shape[:2]
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 1
        stream.codec_context.time_base = TIME_BASE
        return video, stream
