import errno
import json

from RL_Framework.infra.observability.history_collector import HistoryDataCollector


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
