import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from classroom_emotion.import_data import (
    CsvFieldMapping,
    ImportValidationError,
    SessionUploadStore,
    parse_csv,
    parse_jsonl,
    preview_csv_headers,
    records_as_csv,
    write_records_jsonl,
)


class DashboardImportTests(unittest.TestCase):
    def test_parse_jsonl_keeps_valid_records_and_reports_bad_lines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "track_id": "2",
                                "frame_index": "30",
                                "timestamp_seconds": "1.5",
                                "state": "attentive",
                            }
                        ),
                        "not json",
                        json.dumps(
                            {
                                "track_id": 1,
                                "frame_index": 10,
                                "timestamp_seconds": -1,
                                "state": "unknown",
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )

            result = parse_jsonl(path)

        self.assertEqual(len(result.records), 1)
        self.assertEqual(result.skipped_lines, 2)
        self.assertEqual(result.records[0]["track_id"], 2)
        self.assertAlmostEqual(float(result.records[0]["timestamp_seconds"]), 1.5)
        self.assertTrue(result.warnings[0].startswith("line 2:"))

    def test_jsonl_rejects_non_finite_time_and_negative_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "track_id": 1,
                                "frame_index": 1,
                                "timestamp_seconds": float("nan"),
                                "state": "unknown",
                            }
                        ),
                        json.dumps(
                            {
                                "track_id": 1,
                                "frame_index": -1,
                                "timestamp_seconds": 0.0,
                                "state": "unknown",
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )

            result = parse_jsonl(path)

        self.assertEqual(result.records, [])
        self.assertEqual(result.skipped_lines, 2)

    def test_parse_csv_maps_columns_to_canonical_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lesson.csv"
            path.write_text(
                "student,seconds,label,frame\n7,2.5,confusion_cue,75\n7,broken,unknown,76\n",
                encoding="utf-8",
            )

            headers = preview_csv_headers(path)
            result = parse_csv(
                path,
                CsvFieldMapping(
                    track_id="student",
                    timestamp_seconds="seconds",
                    state="label",
                    frame_index="frame",
                ),
            )

        self.assertEqual(headers, ("student", "seconds", "label", "frame"))
        self.assertEqual(result.skipped_lines, 1)
        self.assertEqual(result.records[0]["track_id"], 7)
        self.assertEqual(result.records[0]["frame_index"], 75)
        self.assertEqual(result.records[0]["state"], "confusion_cue")

    def test_parse_csv_without_frame_column_assigns_row_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lesson.csv"
            path.write_text("student,seconds,label\n2,0.5,attentive\n", encoding="utf-8")

            result = parse_csv(
                path,
                CsvFieldMapping("student", "seconds", "label"),
            )

        self.assertEqual(result.records[0]["frame_index"], 0)

    def test_session_store_uses_safe_generated_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SessionUploadStore(directory, "browser/../session")

            uploaded = store.save(io.BytesIO(b'{"value": 1}\n'), "../../results.JSONL")

            self.assertTrue(uploaded.path.is_file())
            self.assertEqual(uploaded.path.suffix, ".jsonl")
            self.assertEqual(uploaded.category, "data")
            self.assertEqual(uploaded.original_name, "results.JSONL")
            self.assertTrue(uploaded.path.is_relative_to(Path(directory).resolve()))

    def test_session_store_rejects_oversized_and_unsupported_uploads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SessionUploadStore(directory, "session", max_file_bytes=4)

            with self.assertRaises(ImportValidationError):
                store.save(io.BytesIO(b"12345"), "too-large.jsonl")
            with self.assertRaises(ImportValidationError):
                store.save(io.BytesIO(b"x"), "payload.exe")
            with self.assertRaises(ImportValidationError):
                store.save(io.BytesIO(b"x"), "results.jsonl", category="../videos")

            self.assertEqual(list(Path(directory).rglob("*.*")), [])

    def test_write_records_jsonl_round_trips_valid_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_records_jsonl(
                Path(directory) / "validated.jsonl",
                [{"track_id": 1, "frame_index": 0, "timestamp_seconds": 0.0,
                  "state": "unknown"}],
            )

            result = parse_jsonl(path)

        self.assertEqual(result.skipped_lines, 0)
        self.assertEqual(result.records[0]["state"], "unknown")

    def test_export_records_as_csv_serializes_nested_values(self) -> None:
        content = records_as_csv(
            [
                {
                    "track_id": 2,
                    "state": "unknown",
                    "evidence": ["cold_start"],
                }
            ]
        )

        decoded = content.decode("utf-8-sig")
        row = next(csv.DictReader(io.StringIO(decoded)))
        self.assertEqual(row["evidence"], '["cold_start"]')
        self.assertEqual(row["state"], "unknown")
        self.assertEqual(row["track_id"], "2")


if __name__ == "__main__":
    unittest.main()
