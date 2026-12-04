import errno
import io
import json

import pytest

from RL_Framework.infra.observability.history_collector import HistoryDataCollector, load_history


def test_history_flush_e2big_preserves_runtime_profile_and_summary(tmp_path, capsys):
    class FailingHistoryFile:
        def __init__(self, handle):
            self.handle = handle

        def write(self, text):
            return self.handle.write(text)

        def flush(self):
            raise OSError(errno.E2BIG, "Argument list too long")

        def close(self):
            self.handle.close()

    profile_path = tmp_path / "runtime_length_profile.jsonl"
    collector = HistoryDataCollector(
        output_dir=str(tmp_path / "history"),
        flush_interval=1,
        length_profile_path=str(profile_path),
    )
    collector.initialize()
    collector._file_handle = FailingHistoryFile(collector._file_handle)

    for step in (69, 70):
        collector.record_step(step=step, sequence_records=[{"input_len": 11, "output_len": 22}])
    collector.finalize()

    assert [json.loads(line)["step"] for line in profile_path.read_text().splitlines()] == [69, 70]
    history_path = next((tmp_path / "history").glob("*history*.jsonl"))
    assert [json.loads(line)["step"] for line in history_path.read_text().splitlines()] == [69]
    summary_path = next((tmp_path / "history").glob("*summary*.json"))
    assert json.loads(summary_path.read_text())["total_steps"] == 2
    assert "detailed history" in capsys.readouterr().out


@pytest.mark.parametrize("failed_step, payload_size, partial_bytes", [
    (68, 0, 20),
    (69, 0, 20),
    (69, 100_000, 70_000),
])
def test_history_e2big_discards_only_the_partial_record(
    tmp_path, failed_step, payload_size, partial_bytes,
):
    class SizeLimitedFile(io.FileIO):
        bytes_until_error = None

        def write(self, data):
            if self.bytes_until_error is None:
                return super().write(data)
            if self.bytes_until_error == 0:
                raise OSError(errno.E2BIG, "Argument list too long")
            written = super().write(memoryview(data)[:self.bytes_until_error])
            self.bytes_until_error -= written
            return written

    profile_path = tmp_path / "runtime_length_profile.jsonl"
    collector = HistoryDataCollector(
        output_dir=str(tmp_path / "history"),
        flush_interval=1,
        length_profile_path=str(profile_path),
    )
    collector.initialize()
    history_path = next((tmp_path / "history").glob("*history*.jsonl"))
    collector._file_handle.close()
    raw_history = SizeLimitedFile(history_path, "w")
    collector._file_handle = io.TextIOWrapper(io.BufferedWriter(raw_history), encoding="utf-8")

    for step in (68, 69, 70):
        if step == failed_step:
            raw_history.bytes_until_error = partial_bytes
        collector.record_step(
            step=step,
            sequence_records=[{"input_len": 11, "output_len": 22}],
            control_plane={"payload": "é" * payload_size} if step == failed_step else {},
        )
    collector.finalize()

    assert [record["step"] for record in load_history(history_path)] == list(range(68, failed_step))
    assert [json.loads(line)["step"] for line in profile_path.read_text().splitlines()] == [68, 69, 70]
    summary_path = next((tmp_path / "history").glob("*summary*.json"))
    assert json.loads(summary_path.read_text())["total_steps"] == 3
