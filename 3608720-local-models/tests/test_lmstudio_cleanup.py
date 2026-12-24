"""Offline regression tests for LM Studio resource ownership."""

import json
from pathlib import Path
import subprocess
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from src import runners

    model = tmp_path / "weights.gguf"
    model.write_bytes(b"benchmark weights")
    runner = runners.LMStudioRunner(model, tmp_path / "runtime.log")
    runner.imported_path = tmp_path / "models" / "Qwen" / "model" / model.name
    app = Mock(pid=100, info={"exe": str(runner.app / "Contents/MacOS/LM Studio")})
    user_backend = Mock(pid=101)
    benchmark_backend = Mock(pid=102)
    processes = [app, user_backend]
    monkeypatch.setattr(runner, "_processes", lambda: list(processes))
    monkeypatch.setattr(runners.psutil, "wait_procs",
                        lambda procs, timeout: ([], [p for p in procs if not p.kill.called]))
    monkeypatch.setattr(runners, "sleep", lambda seconds: None)
    monkeypatch.setattr(runners, "rss_mib", lambda pid: 123.0)
    monkeypatch.setattr(runners.subprocess, "Popen", Mock())
    monkeypatch.setattr(runners.subprocess, "run", Mock())
    response = Mock()
    response.json.return_value = {"data": [{"id": runner.model}]}
    monkeypatch.setattr(runners.requests, "get", Mock(return_value=response))
    monkeypatch.setattr(runner, "_cli", Mock())
    return runner, processes, benchmark_backend


def reply(data):
    return subprocess.CompletedProcess([], 0, json.dumps(data), "")


def assert_preexisting_untouched(processes):
    for process in processes[:2]:
        process.terminate.assert_not_called()
        process.kill.assert_not_called()


@pytest.mark.parametrize("started_before_timeout", [False, True])
def test_startup_timeout_preserves_preexisting_processes(session, started_before_timeout):
    runner, processes, new_process = session
    stopped = reply({"running": False})
    after = reply({"running": started_before_timeout, "port": runner.port})
    runner._cli.side_effect = [stopped, after, reply({})]

    def timeout(*args, **kwargs):
        processes.append(new_process)
        raise subprocess.TimeoutExpired(runner.command, 180)

    subprocess.run.side_effect = timeout
    with pytest.raises(subprocess.TimeoutExpired):
        with runner:
            pytest.fail("Startup should have failed")

    assert_preexisting_untouched(processes)
    new_process.terminate.assert_called_once()
    new_process.kill.assert_called_once()
    expected = [call("server", "status", "--json")] * 2
    if started_before_timeout:
        expected.append(call("server", "stop", check=False))
    assert runner._cli.call_args_list == expected


def test_server_on_another_port_is_preserved(session):
    runner, processes, _ = session
    runner._cli.return_value = reply({"running": True, "port": runner.port + 1})
    with pytest.raises(RuntimeError, match="already serving"):
        with runner:
            pytest.fail("Should preserve the running server")
    subprocess.run.assert_not_called()
    runner._cli.assert_called_once_with("server", "status", "--json")
    assert_preexisting_untouched(processes)


@pytest.mark.parametrize("already_running", [False, True])
def test_cleanup_unloads_only_benchmark_identifier(session, already_running):
    runner, processes, new_process = session
    user_identifier = "qwen-benchmark"

    def cli(*args, **kwargs):
        if args == ("server", "status", "--json"):
            return reply({"running": already_running, "port": runner.port})
        if args[0] == "import":
            runner.imported_path.parent.mkdir(parents=True)
            runner.imported_path.write_bytes(runner.model_path.read_bytes())
        elif args[0] == "ls":
            return reply([{"path": runner.model_file, "modelKey": "indexed-key"}])
        elif args[0] == "load":
            assert args[1] == "indexed-key"
            assert args[args.index("--identifier") + 1] == runner.model
            processes.append(new_process)
        elif args[0] == "ps":
            return reply([{"identifier": user_identifier, "path": runner.model_file},
                          {"identifier": runner.model, "path": runner.model_file}])
        return reply({})

    runner._cli.side_effect = cli
    with runner:
        assert runner.model != user_identifier
        assert runner.server_started is not already_running
    assert_preexisting_untouched(processes)
    new_process.terminate.assert_called_once()
    new_process.kill.assert_called_once()
    unloads = [c for c in runner._cli.call_args_list if c.args[0] == "unload"]
    assert unloads == [call("unload", runner.model, check=False)]
    stops = [c for c in runner._cli.call_args_list if c.args == ("server", "stop")]
    assert stops == ([] if already_running else [call("server", "stop", check=False)])
    assert subprocess.run.call_count == (0 if already_running else 1)
    assert not runner.imported_path.exists()


@pytest.mark.parametrize("failure", [RuntimeError("import failed"), subprocess.TimeoutExpired("import", 180)])
@pytest.mark.parametrize("preexisting,partial_directory", [(False, False), (False, True), (True, False)])
def test_import_failure_cleans_new_file_and_preserves_existing(session, failure, preexisting, partial_directory):
    runner, processes, _ = session
    if preexisting:
        runner.imported_path.parent.mkdir(parents=True)
        runner.imported_path.write_bytes(b"user weights")

    def cli(*args, **kwargs):
        if args == ("server", "status", "--json"):
            return reply({"running": True, "port": runner.port})
        if args[0] == "import":
            assert not preexisting
            if partial_directory:
                runner.imported_path.mkdir(parents=True)
                (runner.imported_path / "partial").write_bytes(b"partial")
            else:
                runner.imported_path.parent.mkdir(parents=True)
                runner.imported_path.write_bytes(b"partial")
        raise failure

    runner._cli.side_effect = cli
    with pytest.raises(type(failure)):
        with runner:
            pytest.fail("Import or model discovery should have failed")
    assert_preexisting_untouched(processes)
    if preexisting:
        assert runner.imported_path.read_bytes() == b"user weights"
        assert runner._cli.call_args_list[-1] == call("ls", "--json")
    else:
        assert not runner.imported_path.exists()
        assert not runner.imported_path.parent.exists()
        assert runner._cli.call_args_list[-1].args[0] == "import"
