# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.distributed.aux_output_connector.activation_archive import (
    ActivationArchive,
    read_activation_chunks,
)


def test_recomputed_positions_preserve_both_executions(tmp_path):
    archive = ActivationArchive(str(tmp_path), {}, 2)
    try:
        archive.append([("a", 0, 2), ("b", 0, 1)], memoryview(b"123456"))
        archive.append([("a", 1, 1)], memoryview(b"78"))
        archive.finish(4, {})
    finally:
        archive.close()
    first, replay = read_activation_chunks(archive.path)
    assert first[1]["spans"] == [["a", 0, 2], ["b", 0, 1]]
    assert first[2] == b"123456"
    assert replay[1]["spans"] == [["a", 1, 1]]
    assert replay[2] == b"78"


@pytest.mark.parametrize("damage", ["truncate", "flip", "extra"])
def test_reader_detects_damaged_payload(tmp_path, damage):
    archive = ActivationArchive(str(tmp_path), {}, 2)
    try:
        archive.append([("a", 0, 1)], memoryview(b"12"))
        archive.finish(1, {})
    finally:
        archive.close()
    data = archive.path / "rows.bin"
    data.write_bytes({"truncate": b"1", "flip": b"13", "extra": b"123"}[damage])
    with pytest.raises(ValueError):
        list(read_activation_chunks(archive.path))


def test_missing_rows_prevent_completion(tmp_path):
    archive = ActivationArchive(str(tmp_path), {}, 2)
    try:
        with pytest.raises(RuntimeError, match="Persisted 0 of 1"):
            archive.finish(1, {})
    finally:
        archive.close()
    assert not (archive.path / "complete.json").exists()


def test_storage_limit_preserves_incomplete_archive(tmp_path):
    import resource
    import signal

    archive = ActivationArchive(str(tmp_path), {}, 2048)
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024, limits[1]))
        with pytest.raises(OSError):
            archive.append([("a", 0, 1)], memoryview(bytes(2048)))
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
        signal.signal(signal.SIGXFSZ, handler)
        archive.close()
    assert not (archive.path / "complete.json").exists()
