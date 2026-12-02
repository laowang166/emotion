import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from classroom_emotion.domain import ClassroomState, StateEstimate
from classroom_emotion.output import JsonlRecordWriter


class OutputMetadataTests(unittest.TestCase):
    def test_writer_attaches_source_metadata_to_every_record(self) -> None:
        estimate = StateEstimate(
            track_id=2,
            timestamp_seconds=1.0,
            state=ClassroomState.UNKNOWN,
            probabilities={"neutral": 1.0},
            observation_count=1,
        )
        record = SimpleNamespace(
            frame_index=30,
            box=(10.0, 20.0, 90.0, 100.0),
            estimate=estimate,
        )
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "results.jsonl"
            with JsonlRecordWriter(
                output_path,
                metadata={"run_id": "run-1", "source_id": "source-1"},
            ) as writer:
                writer.write(record)

            emitted = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(emitted["run_id"], "run-1")
        self.assertEqual(emitted["source_id"], "source-1")
        self.assertEqual(emitted["frame_index"], 30)


if __name__ == "__main__":
    unittest.main()
