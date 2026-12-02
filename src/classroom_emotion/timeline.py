"""Time-based selection helpers for dashboard video playback."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def records_at_time(
    records: Iterable[Mapping[str, Any]],
    timestamp_seconds: float,
    *,
    track_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Return the latest record at or before a playback time for each student."""
    if timestamp_seconds < 0:
        raise ValueError("timestamp_seconds must be non-negative")

    latest_by_track: dict[int, tuple[tuple[float, int], dict[str, Any]]] = {}
    for source_record in records:
        try:
            record = dict(source_record)
            record_time = float(record["timestamp_seconds"])
            frame_index = int(record.get("frame_index", 0))
            track_id = int(record["track_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("records must contain valid time, frame, and track fields") from error
        if record_time > timestamp_seconds:
            continue
        if track_ids is not None and track_id not in track_ids:
            continue
        order = (record_time, frame_index)
        previous = latest_by_track.get(track_id)
        if previous is None or order >= previous[0]:
            latest_by_track[track_id] = (order, record)

    return [latest_by_track[track_id][1] for track_id in sorted(latest_by_track)]


def nearest_record_time(
    records: Sequence[Mapping[str, Any]],
    target_seconds: float,
) -> float | None:
    """Find the nearest record timestamp for seeking from a chart or record list."""
    if not records:
        return None
    timestamps = [float(record["timestamp_seconds"]) for record in records]
    return min(timestamps, key=lambda timestamp: (abs(timestamp - target_seconds), timestamp))


def clamp_playback_time(timestamp_seconds: float, duration_seconds: float) -> float:
    """Clamp a browser playback event to the decoded media duration."""
    if duration_seconds <= 0:
        return 0.0
    return min(max(timestamp_seconds, 0.0), duration_seconds)
