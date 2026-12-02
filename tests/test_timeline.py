import unittest

from classroom_emotion.timeline import (
    clamp_playback_time,
    nearest_record_time,
    records_at_time,
)


class TimelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            {"track_id": 2, "timestamp_seconds": 1.0, "frame_index": 30, "state": "a"},
            {"track_id": 1, "timestamp_seconds": 2.0, "frame_index": 60, "state": "b"},
            {"track_id": 2, "timestamp_seconds": 3.0, "frame_index": 90, "state": "c"},
            {"track_id": 2, "timestamp_seconds": 3.0, "frame_index": 95, "state": "d"},
            {"track_id": 1, "timestamp_seconds": 5.0, "frame_index": 150, "state": "e"},
        ]

    def test_records_at_time_selects_latest_per_track_at_or_before_time(self) -> None:
        selected = records_at_time(reversed(self.records), 3.2)

        self.assertEqual([record["track_id"] for record in selected], [1, 2])
        self.assertEqual(selected[1]["state"], "d")
        self.assertEqual(selected[1]["frame_index"], 95)

    def test_records_at_time_can_rewind_and_filter_tracks(self) -> None:
        rewound = records_at_time(self.records, 1.5, track_ids={1, 2})
        filtered = records_at_time(self.records, 5.0, track_ids={1})

        self.assertEqual([record["track_id"] for record in rewound], [2])
        self.assertEqual([record["track_id"] for record in filtered], [1])
        self.assertEqual(filtered[0]["state"], "e")

    def test_time_before_first_record_returns_no_students(self) -> None:
        self.assertEqual(records_at_time(self.records, 0.5), [])

    def test_nearest_record_time_resolves_ties_deterministically(self) -> None:
        records = [
            {"timestamp_seconds": 4.0},
            {"timestamp_seconds": 2.0},
        ]

        self.assertEqual(nearest_record_time(records, 3.0), 2.0)
        self.assertIsNone(nearest_record_time([], 3.0))

    def test_clamp_playback_time_handles_boundaries(self) -> None:
        self.assertEqual(clamp_playback_time(-1.0, 10.0), 0.0)
        self.assertEqual(clamp_playback_time(8.0, 10.0), 8.0)
        self.assertEqual(clamp_playback_time(12.0, 10.0), 10.0)
        self.assertEqual(clamp_playback_time(5.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
