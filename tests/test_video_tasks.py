import tempfile
import threading
import unittest
from pathlib import Path

from classroom_emotion.video_tasks import VideoAnalysisTask, VideoTaskManager


class VideoTaskManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.task = VideoAnalysisTask(
            source_id="source-1",
            source_name="lesson.mp4",
            video_path=root / "source.mp4",
            result_path=root / "results.jsonl",
            total_frames=4,
        )
        self.manager = VideoTaskManager()

    def test_task_reports_progress_and_completes(self) -> None:
        def worker(task: VideoAnalysisTask) -> dict[str, object]:
            task.update(frames_processed=4, timestamp_seconds=3.0)
            return {"observations": 2}

        self.manager.start(self.task, worker)

        self.assertTrue(self.task.wait(2.0))
        snapshot = self.task.snapshot()
        self.assertEqual(snapshot["status"], "completed")
        self.assertEqual(snapshot["progress"], 1.0)
        self.assertEqual(snapshot["source_name"], "lesson.mp4")
        self.assertEqual(snapshot["summary"], {"observations": 2})

    def test_task_failure_is_captured(self) -> None:
        def worker(task: VideoAnalysisTask) -> dict[str, object]:
            raise RuntimeError("model missing")

        self.manager.start(self.task, worker)

        self.assertTrue(self.task.wait(2.0))
        snapshot = self.task.snapshot()
        self.assertEqual(snapshot["status"], "failed")
        self.assertIn("model missing", snapshot["error"])

    def test_only_one_task_can_run_at_a_time(self) -> None:
        release = threading.Event()
        started = threading.Event()

        def worker(task: VideoAnalysisTask) -> dict[str, object]:
            started.set()
            release.wait(2.0)
            return {}

        self.manager.start(self.task, worker)
        self.assertTrue(started.wait(1.0))
        second = VideoAnalysisTask(
            source_id="source-2",
            video_path=self.task.video_path,
            result_path=self.task.result_path,
        )
        with self.assertRaisesRegex(RuntimeError, "already running"):
            self.manager.start(second, worker)
        release.set()
        self.task.wait(2.0)

    def test_cancel_request_finishes_as_cancelled(self) -> None:
        started = threading.Event()
        finish = threading.Event()

        def worker(task: VideoAnalysisTask) -> dict[str, object]:
            started.set()
            finish.wait(2.0)
            return {}

        self.manager.start(self.task, worker)
        self.assertTrue(started.wait(1.0))
        self.task.cancel()
        finish.set()
        self.assertTrue(self.task.wait(2.0))
        self.assertEqual(self.task.snapshot()["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
