"""Tests for manifest creation and validation."""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.manifest import validate_manifest


def _create_test_manifest(entries, path):
    """Helper to write a test manifest."""
    with open(path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


def test_validate_manifest_valid():
    """A well-formed manifest should pass validation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manifest_path = Path(tmpdir) / "data.jsonl"
        # Create a dummy audio file so file-exist check passes
        audio_path = Path(tmpdir) / "test.wav"
        audio_path.touch()

        _create_test_manifest(
            [
                {
                    "path": str(audio_path),
                    "duration": 10.0,
                    "sample_rate": 32000,
                    "description": "test track",
                }
            ],
            manifest_path,
        )

        report = validate_manifest(manifest_path, check_files_exist=True)
        assert report["total"] == 1
        assert report["valid"] == 1
        assert len(report["errors"]) == 0


def test_validate_manifest_missing_fields():
    """Entries missing required fields should be flagged as errors."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manifest_path = Path(tmpdir) / "data.jsonl"
        _create_test_manifest(
            [{"path": "/nonexistent/file.wav"}],  # missing duration, sample_rate
            manifest_path,
        )

        report = validate_manifest(manifest_path, check_files_exist=False)
        assert report["valid"] == 0
        assert len(report["errors"]) > 0


def test_validate_manifest_no_description_warning():
    """Entries without description should produce a warning."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manifest_path = Path(tmpdir) / "data.jsonl"
        audio_path = Path(tmpdir) / "test.wav"
        audio_path.touch()

        _create_test_manifest(
            [
                {
                    "path": str(audio_path),
                    "duration": 10.0,
                    "sample_rate": 32000,
                }
            ],
            manifest_path,
        )

        report = validate_manifest(manifest_path, check_files_exist=True)
        assert report["valid"] == 1
        assert len(report["warnings"]) > 0
