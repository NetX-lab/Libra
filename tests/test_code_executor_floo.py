"""Support code for Test code executor Floo mode.

Offline tests: a fake floo_sandbox module stands in for the SDK, so no
network or Floo API key is needed.
"""

import os
import types
import unittest
from unittest import mock

from RL_Framework.env import code_executor as ce


class _FakeStdin:
    def __init__(self):
        self.data = ""
        self.eof = False

    def write(self, data):
        self.data += data

    def write_eof(self):
        self.eof = True

    def drain(self):
        pass


class _FakeStream:
    def __init__(self, text):
        self._text = text

    def read(self):
        return self._text


class _FakeProcess:
    """Echoes stdin to stdout, unless the code contains 'raise'."""

    def __init__(self, code):
        self._code = code
        self.stdin = _FakeStdin()

    @property
    def stdout(self):
        return _FakeStream("" if "raise" in self._code else self.stdin.data)

    @property
    def stderr(self):
        return _FakeStream("RuntimeError: boom\n" if "raise" in self._code else "")

    def wait(self):
        return 1 if "raise" in self._code else 0


class _FakeFilesystem:
    def __init__(self, sandbox):
        self._sandbox = sandbox

    def write_text(self, data, remote_path):
        self._sandbox.code = data
        self._sandbox.path = remote_path


class _FakeSandbox:
    created = []

    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.code = None
        self.path = None
        self.terminated = False
        self.filesystem = _FakeFilesystem(self)
        _FakeSandbox.created.append(self)

    def exec(self, *args, timeout=None):
        self.exec_args = args
        self.exec_timeout = timeout
        return _FakeProcess(self.code)

    def terminate(self):
        self.terminated = True


def _fake_sdk():
    return types.SimpleNamespace(
        App=types.SimpleNamespace(
            lookup=lambda name, create_if_missing=False: ("app", name)
        ),
        Image=types.SimpleNamespace(debian_slim=lambda: "debian-slim"),
        Sandbox=types.SimpleNamespace(create=lambda **kwargs: _FakeSandbox(kwargs)),
    )


class TestFlooCodeExecutor(unittest.TestCase):
    def setUp(self):
        _FakeSandbox.created = []
        ce._floo_app = None
        ce._floo_app_name = None
        patchers = [
            mock.patch.object(ce, "floo_sandbox", _fake_sdk()),
            mock.patch.object(ce, "_HAS_FLOO_SANDBOX", True),
            mock.patch.dict(os.environ, {"FLOO_API_KEY": "test-key"}),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(setattr, ce, "_floo_app", None)
        self.addCleanup(setattr, ce, "_floo_app_name", None)

    def test_success_and_wrong_answer(self):
        results, metadata = ce.floo_check_correctness(
            {"inputs": ["hello\n", "hello\n"], "outputs": ["hello", "goodbye"]},
            "print(input())",
            timeout=5,
        )
        self.assertEqual(results, [True, False])
        self.assertEqual(metadata[0]["status"], "success")
        self.assertEqual(metadata[1]["status"], "wrong_answer")
        # One isolated, network-blocked sandbox per case, always terminated.
        self.assertEqual(len(_FakeSandbox.created), 2)
        for sandbox in _FakeSandbox.created:
            self.assertTrue(sandbox.terminated)
            self.assertTrue(sandbox.kwargs["block_network"])
            self.assertEqual(sandbox.exec_args[0], "python3")

    def test_runtime_error(self):
        results, metadata = ce.floo_check_correctness(
            {"inputs": [""], "outputs": [""]},
            "raise RuntimeError('boom')",
            timeout=5,
        )
        self.assertEqual(results, [-2])
        self.assertEqual(metadata[0]["status"], "runtime_error")

    def test_missing_sdk_is_api_error(self):
        with mock.patch.object(ce, "_HAS_FLOO_SANDBOX", False):
            results, metadata = ce.floo_check_correctness(
                {"inputs": [""], "outputs": [""]}, "print(1)", timeout=5
            )
        self.assertEqual(results, [-1])
        self.assertEqual(metadata[0]["status"], "api_error")
        self.assertIn("pip install floo-sandbox", metadata[0]["api_request_error"])

    def test_mode_validation(self):
        executor = ce.CodeExecutor(mode="floo", timeout=5)
        self.assertEqual(executor.mode, "floo")
        with self.assertRaises(ValueError):
            ce.CodeExecutor(mode="floo", language="cpp")
        with self.assertRaises(ValueError):
            ce.CodeExecutor(mode="bogus")


if __name__ == "__main__":
    unittest.main()
