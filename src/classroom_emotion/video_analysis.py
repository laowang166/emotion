"""Reusable video analysis worker for dashboard uploads and CLI-style models."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from typing import Any

from classroom_emotion.config import load_config
from classroom_emotion.video_tasks import VideoAnalysisTask


def analyze_uploaded_video(
    task: VideoAnalysisTask,
    *,
    detector_type: str,
    detector_model: str,
    emotion_model: str,
    identity_model: str,
    device: str,
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """Analyze one uploaded video while publishing progress to a dashboard task."""
    from classroom_emotion.cli import build_analysis_backends
    from classroom_emotion.detection.facial_cues import build_face_cue_extractor
    from classroom_emotion.output import JsonlRecordWriter
    from classroom_emotion.pipeline import VideoAnalysisPipeline
    from classroom_emotion.video import VideoFrameSource

    config = load_config(config_path)
    config = replace(config, detection=replace(config.detection, model=detector_type))
    backends = build_analysis_backends(
        Namespace(
            synthetic=False,
            detector_model=detector_model,
            emotion_model=emotion_model,
            identity_model=identity_model,
            identity_optional=True,
            device=device,
        ),
        config,
    )
    detector, classifier, identity_extractor = backends
    facial_cue_extractor = build_face_cue_extractor(
        config.face_cues.enabled, config.face_cues.model
    )
    pipeline = VideoAnalysisPipeline(
        detector=detector,
        classifier=classifier,
        config=config,
        identity_extractor=identity_extractor,
        facial_cue_extractor=facial_cue_extractor,
    )
    source = VideoFrameSource(task.video_path)
    source_info = source.info
    task.update(total_frames=source_info.frame_count)
    writer = JsonlRecordWriter(
        task.result_path,
        flush_each_write=True,
        metadata={
            "run_id": task.task_id,
            "source_id": task.source_id,
            "source_name": task.source_name or task.video_path.name,
        },
    )

    def task_frames():
        for frame in source:
            if task.cancel_requested:
                break
            task.update(
                frames_processed=frame.index + 1,
                timestamp_seconds=frame.timestamp_seconds,
            )
            yield frame

    try:
        summary = pipeline.analyze(
            task_frames(),
            on_record=writer.write,
            on_identity_remap=writer.remap_track_id,
        )
    finally:
        writer.close()
        pipeline.close()
        source.close()

    duration_seconds = source_info.frame_count / source_info.fps if source_info.fps > 0 else 0.0
    return {
        "frames_processed": summary.frames_processed,
        "observations": summary.observations,
        "unique_tracks": summary.track_count,
        "duration_seconds": duration_seconds,
        "width": source_info.width,
        "height": source_info.height,
        "fps": source_info.fps,
    }
