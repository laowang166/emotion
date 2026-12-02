"""Validated import and session-local storage for dashboard data files."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable, Mapping

DATA_EXTENSIONS = frozenset({".csv", ".jsonl"})
DOCUMENT_EXTENSIONS = frozenset({".doc", ".docx", ".md", ".pdf", ".txt"})
VIDEO_EXTENSIONS = frozenset({".mkv", ".mov", ".mp4", ".webm"})
REQUIRED_RECORD_FIELDS = frozenset(
    {"frame_index", "state", "timestamp_seconds", "track_id"}
)
STORAGE_CATEGORIES = frozenset({"data", "documents", "videos"})
_SAFE_CHARACTER_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


class ImportValidationError(ValueError):
    """Raised when an imported file cannot be accepted or mapped safely."""


@dataclass(frozen=True, slots=True)
class ImportResult:
    """Parsed dashboard records and non-fatal warnings."""

    records: list[dict[str, object]]
    skipped_lines: int = 0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StoredUpload:
    """Metadata for an upload written beneath a session-owned directory."""

    source_id: str
    original_name: str
    path: Path
    size_bytes: int
    category: str


@dataclass(frozen=True, slots=True)
class CsvFieldMapping:
    """Map CSV headings to the canonical dashboard record fields."""

    track_id: str
    timestamp_seconds: str
    state: str
    frame_index: str | None = None


class SessionUploadStore:
    """Store uploaded files under a session id without trusting client filenames."""

    def __init__(
        self,
        root: str | Path,
        session_id: str,
        *,
        max_file_bytes: int = 500 * 1024 * 1024,
    ) -> None:
        safe_session_id = _safe_component(session_id, "session id")
        self._root = Path(root).resolve()
        self._session_directory = self._root / safe_session_id
        self._max_file_bytes = max_file_bytes
        if max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive")

    def save(
        self,
        stream: BinaryIO,
        original_name: str,
        *,
        category: str | None = None,
    ) -> StoredUpload:
        extension = Path(original_name).suffix.lower()
        inferred_category = infer_category(extension)
        if inferred_category is None:
            raise ImportValidationError(f"unsupported file type: {extension or '(none)'}")
        resolved_category = category or inferred_category
        if resolved_category not in STORAGE_CATEGORIES or resolved_category != inferred_category:
            raise ImportValidationError("upload category does not match the file type")

        self._session_directory.mkdir(parents=True, exist_ok=True)
        source_id = uuid.uuid4().hex
        stored_name = f"{source_id}{extension}"
        destination = self._session_directory / resolved_category / stored_name
        destination.parent.mkdir(parents=True, exist_ok=True)

        size_bytes = 0
        try:
            with destination.open("xb") as output:
                while chunk := stream.read(1024 * 1024):
                    if not isinstance(chunk, bytes):
                        raise ImportValidationError("uploaded file must provide binary content")
                    size_bytes += len(chunk)
                    if size_bytes > self._max_file_bytes:
                        raise ImportValidationError(
                            f"file exceeds the {self._max_file_bytes}-byte upload limit"
                        )
                    output.write(chunk)
        except Exception:
            destination.unlink(missing_ok=True)
            raise

        return StoredUpload(
            source_id=source_id,
            original_name=Path(original_name).name,
            path=destination,
            size_bytes=size_bytes,
            category=resolved_category,
        )


def infer_category(extension: str) -> str | None:
    normalized = extension.lower()
    if normalized in DATA_EXTENSIONS:
        return "data"
    if normalized in DOCUMENT_EXTENSIONS:
        return "documents"
    if normalized in VIDEO_EXTENSIONS:
        return "videos"
    return None


def parse_records(
    path: str | Path,
    *,
    csv_mapping: CsvFieldMapping | None = None,
) -> ImportResult:
    source = Path(path)
    extension = source.suffix.lower()
    if extension == ".jsonl":
        return parse_jsonl(source)
    if extension == ".csv":
        if csv_mapping is None:
            raise ImportValidationError("CSV field mapping is required")
        return parse_csv(source, csv_mapping)
    raise ImportValidationError(f"unsupported data file type: {extension or '(none)'}")


def parse_jsonl(path: str | Path) -> ImportResult:
    records: list[dict[str, object]] = []
    skipped_lines = 0
    warnings: list[str] = []
    source = Path(path)

    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                records.append(validate_record(payload, line_number=line_number))
            except (json.JSONDecodeError, ImportValidationError) as error:
                skipped_lines += 1
                warnings.append(f"line {line_number}: {error}")

    records.sort(key=_record_sort_key)
    return ImportResult(records, skipped_lines, tuple(warnings))


def preview_csv_headers(path: str | Path) -> tuple[str, ...]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ImportValidationError("CSV file does not contain a header row")
        headers = tuple(header.strip() for header in reader.fieldnames if header.strip())
        if not headers:
            raise ImportValidationError("CSV header row is empty")
        return headers


def parse_csv(path: str | Path, mapping: CsvFieldMapping) -> ImportResult:
    records: list[dict[str, object]] = []
    skipped_lines = 0
    warnings: list[str] = []

    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or ())
        requested_fields = {
            mapping.track_id,
            mapping.timestamp_seconds,
            mapping.state,
        }
        if mapping.frame_index is not None:
            requested_fields.add(mapping.frame_index)
        missing_headers = sorted(requested_fields - headers)
        if missing_headers:
            raise ImportValidationError(
                f"CSV is missing mapped columns: {', '.join(missing_headers)}"
            )

        for line_number, row in enumerate(reader, start=2):
            payload: dict[str, object] = {
                "track_id": row.get(mapping.track_id),
                "timestamp_seconds": row.get(mapping.timestamp_seconds),
                "state": row.get(mapping.state),
                "frame_index": row.get(mapping.frame_index)
                if mapping.frame_index is not None
                else line_number - 2,
            }
            try:
                records.append(validate_record(payload, line_number=line_number))
            except ImportValidationError as error:
                skipped_lines += 1
                warnings.append(f"line {line_number}: {error}")

    records.sort(key=_record_sort_key)
    return ImportResult(records, skipped_lines, tuple(warnings))


def validate_record(
    payload: object,
    *,
    line_number: int | None = None,
) -> dict[str, object]:
    prefix = f"record {line_number}" if line_number is not None else "record"
    if not isinstance(payload, Mapping):
        raise ImportValidationError(f"{prefix} must be a JSON object")

    missing = sorted(REQUIRED_RECORD_FIELDS - payload.keys())
    if missing:
        raise ImportValidationError(f"{prefix} is missing fields: {', '.join(missing)}")

    record = dict(payload)
    try:
        track_id = int(record["track_id"])
        frame_index = int(record["frame_index"])
        timestamp = float(record["timestamp_seconds"])
    except (TypeError, ValueError) as error:
        raise ImportValidationError(f"{prefix} has invalid numeric fields") from error
    if frame_index < 0:
        raise ImportValidationError(f"{prefix} frame_index must be non-negative")
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ImportValidationError(
            f"{prefix} timestamp_seconds must be a finite non-negative number"
        )
    record["track_id"] = track_id
    record["frame_index"] = frame_index
    if not isinstance(record["state"], str) or not record["state"].strip():
        raise ImportValidationError(f"{prefix} state must be a non-empty string")
    record["timestamp_seconds"] = timestamp
    record["state"] = record["state"].strip()
    return record


def _record_sort_key(record: Mapping[str, object]) -> tuple[float, int, int]:
    return (
        float(record["timestamp_seconds"]),
        int(record["frame_index"]),
        int(record["track_id"]),
    )


def _safe_component(value: str, label: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{label} must not be empty")
    sanitized = _SAFE_CHARACTER_PATTERN.sub("-", stripped)
    if sanitized in {".", ".."}:
        raise ValueError(f"{label} is invalid")
    return sanitized[:128]


def records_as_csv(records: Iterable[Mapping[str, object]]) -> bytes:
    materialized = list(records)
    if not materialized:
        return b""
    fieldnames = sorted({key for record in materialized for key in record})
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(_csv_serializable_record(record) for record in materialized)
    return buffer.getvalue().encode("utf-8-sig")


def write_records_jsonl(path: str | Path, records: Iterable[Mapping[str, object]]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n")
    return destination


def _csv_serializable_record(record: Mapping[str, object]) -> dict[str, object]:
    return {
        key: json.dumps(value, ensure_ascii=False)
        if isinstance(value, (dict, list, tuple))
        else value
        for key, value in record.items()
    }
