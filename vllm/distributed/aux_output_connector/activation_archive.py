# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequential, versioned archive of forward-pass residual streams."""

import json
import os
import sys
from pathlib import Path
from tempfile import mkdtemp
from zlib import crc32


class ActivationArchive:
    def __init__(self, root: str, schema: dict, row_bytes: int):
        Path(root).mkdir(parents=True, exist_ok=True)
        self.path = Path(mkdtemp(prefix="activations-", dir=root))
        self.data = (self.path / "rows.bin").open("xb")
        self.index = (self.path / "index.jsonl").open("x")
        self.row_bytes = row_bytes
        self.rows = 0
        self.chunks = 0
        self._record(
            dict(version=1, byteorder=sys.byteorder, row_bytes=row_bytes, **schema)
        )

    def _record(self, record: dict):
        self.index.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.index.flush()

    def append(self, spans: list[tuple[str, int, int]], payload: memoryview):
        rows = sum(count for _, _, count in spans)
        if not rows or payload.nbytes != rows * self.row_bytes:
            raise ValueError("Activation payload does not match scheduled spans")
        offset = self.data.tell()
        if self.data.write(payload) != payload.nbytes:
            raise OSError("Short activation write")
        self.data.flush()
        self._record(
            dict(
                chunk=self.chunks,
                offset=offset,
                rows=rows,
                spans=spans,
                crc32=crc32(payload),
            )
        )
        self.rows += rows
        self.chunks += 1

    def finish(self, expected: int, metrics: dict):
        if self.rows != expected:
            raise RuntimeError(f"Persisted {self.rows} of {expected} scheduled rows")
        os.fsync(self.data.fileno())
        os.fsync(self.index.fileno())
        summary = dict(
            scheduled_rows=expected,
            written_rows=self.rows,
            chunks=self.chunks,
            payload_bytes=self.data.tell(),
            **metrics,
        )
        pending = self.path / "summary.tmp"
        with pending.open("x") as out:
            json.dump(summary, out)
            out.flush()
            os.fsync(out.fileno())
        pending.rename(self.path / "complete.json")

    def close(self):
        try:
            self.data.close()
        finally:
            self.index.close()


def read_activation_chunks(path: Path):
    """Yield (schema, index record, payload bytes) from a finalized archive.

    Exhaust the iterator to verify the final row and byte counts.
    """
    summary = json.loads((path / "complete.json").read_text())
    offset = rows = chunks = 0
    with (path / "index.jsonl").open() as index, (path / "rows.bin").open("rb") as data:
        schema = json.loads(next(index))
        if schema["version"] != 1:
            raise ValueError("Unsupported activation archive version")
        for line in index:
            record = json.loads(line)
            count = record["rows"]
            if (
                record["chunk"] != chunks
                or record["offset"] != offset
                or count <= 0
                or sum(span[2] for span in record["spans"]) != count
            ):
                raise ValueError(f"Inconsistent activation index at chunk {chunks}")
            size = count * schema["row_bytes"]
            payload = data.read(size)
            if len(payload) != size or crc32(payload) != record["crc32"]:
                raise ValueError(f"Corrupt activation payload at chunk {chunks}")
            yield schema, record, payload
            chunks += 1
            rows += count
            offset += size
        if (
            data.read(1)
            or chunks != summary["chunks"]
            or offset != summary["payload_bytes"]
            or rows != summary["scheduled_rows"]
            or rows != summary["written_rows"]
        ):
            raise ValueError("Activation archive totals disagree")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Verify a finalized activation archive"
    )
    parser.add_argument("archive", type=Path)
    root = parser.parse_args().archive
    for _ in read_activation_chunks(root):
        pass
    print((root / "complete.json").read_text())
