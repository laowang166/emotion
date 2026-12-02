"""Threaded, session-local state for uploaded video analysis tasks."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TaskWorker = Callable[["VideoAnalysisTask"], Any]


@dataclass(slots=True)
class VideoAnalysisTask:
    """Mutable task state observed by a dashboard without blocking inference."""

    source_id: str
    video_path: Path
    result_path: Path
    source_name: str = ""
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "queued"
    frames_processed: int = 0
    total_frames: int = 0
    timestamp_seconds: float = 0.0
    error: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    _cancel_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def cancel(self) -> None:
        self._cancel_event.set()

    def update(
        self,
        *,
        frames_processed: int | None = None,
        total_frames: int | None = None,
        timestamp_seconds: float | None = None,
    ) -> None:
        with self._lock:
            if frames_processed is not None:
                self.frames_processed = max(0, frames_processed)
            if total_frames is not None:
                self.total_frames = max(0, total_frames)
            if timestamp_seconds is not None:
                self.timestamp_seconds = max(0.0, timestamp_seconds)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            progress = (
                self.frames_processed / self.total_frames
                if self.total_frames > 0
                else 0.0
            )
            return {
                "task_id": self.task_id,
                "source_id": self.source_id,
                "source_name": self.source_name,
                "status": self.status,
                "frames_processed": self.frames_processed,
                "total_frames": self.total_frames,
                "progress": min(max(progress, 0.0), 1.0),
                "timestamp_seconds": self.timestamp_seconds,
                "video_path": str(self.video_path),
                "result_path": str(self.result_path),
                "error": self.error,
                "summary": dict(self.summary),
            }

    def wait(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()


class VideoTaskManager:
    """Manage one foreground inference task per browser session."""

    def __init__(self) -> None:
        self._tasks: dict[str, VideoAnalysisTask] = {}
        self._lock = threading.Lock()

    def start(self, task: VideoAnalysisTask, worker: TaskWorker) -> VideoAnalysisTask:
        with self._lock:
            if any(
                existing.status in {"queued", "running"}
                for existing in self._tasks.values()
            ):
                raise RuntimeError("a video analysis task is already running")
            self._tasks[task.task_id] = task

        def run() -> None:
            with task._lock:
                task.status = "running"
            try:
                result = worker(task)
                if task.cancel_requested:
                    status = "cancelled"
                else:
                    status = "completed"
                with task._lock:
                    task.summary = dict(result or {})
                    task.status = status
            except Exception as error:
                with task._lock:
                    task.error = str(error)
                    task.status = "failed"

        task._thread = threading.Thread(
            target=run,
            name=f"video-analysis-{task.task_id[:8]}",
            daemon=True,
        )
        task._thread.start()
        return task

    def get(self, task_id: str) -> VideoAnalysisTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def latest(self) -> VideoAnalysisTask | None:
        with self._lock:
            if not self._tasks:
                return None
            return next(reversed(self._tasks.values()))
