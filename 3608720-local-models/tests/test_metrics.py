"""Offline checks for benchmark calculations and persisted real measurements."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("local_model_metrics", ROOT / "src" / "metrics.py")
metrics = module_from_spec(spec)
spec.loader.exec_module(metrics)
average_runs, degradation_ratio = metrics.average_runs, metrics.degradation_ratio
generation_metrics, render_charts = metrics.generation_metrics, metrics.render_charts
stress_summary, stress_test, table_rows = metrics.stress_summary, metrics.stress_test, metrics.table_rows


def test_generation_metrics():
    assert generation_metrics(10, 10.2, 12, 40) == pytest.approx({
        "ttft_s": 0.2, "total_s": 2, "output_tokens": 40, "tokens_per_s": 20,
    })
    with pytest.raises(ValueError):
        generation_metrics(0, None, 1, 0)


def test_stress_summary():
    runs = [{"total_s": value, "output_tokens": 10} for value in range(1, 6)]
    summary = stress_summary(runs, 5)
    assert summary == pytest.approx({
        "requests": 5, "wall_s": 5, "mean_latency_s": 3, "p95_latency_s": 4.8,
        "requests_per_s": 1, "tokens_per_s": 10,
    })
    assert degradation_ratio({"mean_latency_s": 2}, summary) == 1.5
    with pytest.raises(ValueError):
        stress_summary([], 1)


@pytest.mark.parametrize("parallel,count", [(False, 10), (True, 5)])
def test_stress_test(parallel, count):
    def generate(prompt):
        assert prompt == "same"
        return {"total_s": 1, "output_tokens": 10}

    result = stress_test(generate, "same", count, parallel)
    assert len(result["runs"]) == count
    assert result["summary"]["requests"] == count
    assert result["summary"]["mean_latency_s"] == 1


@pytest.fixture(scope="module")
def results():
    return json.loads((ROOT / "reports" / "benchmark_results.json").read_text())


def check_run(run):
    assert 0 <= run["ttft_s"] <= run["total_s"]
    assert run["total_s"] > 0
    assert run["output_tokens"] > 0
    assert run["tokens_per_s"] == pytest.approx(run["output_tokens"] / run["total_s"])
    assert run["rss_peak_mib"] > 0
    assert run["cpu_mean_percent"] >= 0
    assert run["output"].strip()


def test_report_schema(results):
    assert results["schema_version"] == 1
    assert 150 <= results["prompt_token_counts"]["task1"] <= 250
    assert results["prompt_token_counts"]["long"] >= 500
    assert set(results["task1"]) == {
        "transformers MPS", "llama.cpp Metal", "Ollama Metal", "LM Studio Metal"
    }
    for name, runtime in results["task1"].items():
        assert runtime["status"] == ("ok" if name == "LM Studio Metal" else "measured")
        assert len(runtime["runs"]) == 3
        for run in runtime["runs"]:
            check_run(run)
        assert runtime["average"] == pytest.approx(average_runs(runtime["runs"]))
        assert runtime["model_mib"] > 0
        assert runtime["setup_s"] > 0
        assert runtime["load_s"] > 0
        assert runtime["download_s"] > 0
        assert runtime["idle_rss_mib"] > 0

    assert all(run["mps_driver_allocated_mib"] > 0
               for run in results["task1"]["transformers MPS"]["runs"])
    assert results["task1"]["Ollama Metal"]["loaded_models"]["models"][0]["size_vram"] > 0
    lmstudio = results["task1"]["LM Studio Metal"]
    assert lmstudio["api_url"] == "http://127.0.0.1:1234/v1"
    assert lmstudio["openai_api"] is True
    assert lmstudio["model_mib"] == results["task1"]["llama.cpp Metal"]["model_mib"]
    assert lmstudio["model_sha256"] == "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
    assert "metal" in lmstudio["gpu_offload"]["engine"]
    assert int(lmstudio["gpu_offload"]["flags"]["--n-gpu-layers"]) > 0
    loaded = lmstudio["loaded_models"][0]
    assert loaded["path"] == lmstudio["model_file"]
    assert loaded["quantization"]["name"] == "Q4_K_M"
    assert loaded["contextLength"] == 2048
    assert loaded["parallel"] == 1
    assert lmstudio["setup_s"] == pytest.approx(sum(
        lmstudio[key] for key in ("download_s", "load_s", "import_s", "server_start_s")
    ))
    for run in lmstudio["runs"]:
        assert run["ttft_s"] > 0
        assert run["cpu_mean_percent"] > 0
        assert run["prompt_tokens"] > 0
        assert run["sample_count"] >= 2
        assert run["token_count_source"] == "API usage"
        assert run["finish_reason"] in ("length", "stop")

    for task, names, quality_names in [
        ("task2", {"Q4_K_M", "Q5_K_M", "Q8_0"}, {"logic", "code", "summary"}),
        ("task4", {"0.5B", "1.5B", "3B"}, {"logic", "math", "code", "explanation"}),
    ]:
        assert set(results[task]) == names
        for record in results[task].values():
            check_run(record["performance"])
            assert record["load_s"] > 0
            assert record["model_mib"] > 0
            if task == "task2":
                assert record["performance"]["prompt_tokens"] >= 500
            assert set(record["quality"]) == quality_names
            for run in record["quality"].values():
                check_run(run)

    assert set(results["task3"]) == {"CPU", "Metal"}
    assert not results["task3"]["CPU"]["metal_buffers"]
    assert sum(buffer["mib"] for buffer in results["task3"]["Metal"]["metal_buffers"]) > 0
    for record in results["task3"].values():
        check_run(record["performance"])
        for mode, count in [("sequential", 10), ("parallel", 5)]:
            stress = record[mode]
            assert len(stress["runs"]) == count
            for run in stress["runs"]:
                check_run(run)
            assert stress["summary"] == pytest.approx(
                stress_summary(stress["runs"], stress["summary"]["wall_s"])
            )
        assert record["degradation_ratio"] == pytest.approx(degradation_ratio(
            record["sequential"]["summary"], record["parallel"]["summary"]
        ))


def test_table_and_charts(results, tmp_path):
    runtime_rows = table_rows(results, "task1")
    assert len(runtime_rows) == 4
    assert all(row["tokens_per_s"] > 0 for row in runtime_rows)
    assert len(table_rows(results, "task2")) == 3
    assert len(table_rows(results, "task3")) == 2
    assert len(table_rows(results, "task4")) == 3
    charts = render_charts(results, tmp_path)
    assert len(charts) == 7
    for chart in charts:
        assert chart.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("name", ["LM Studio", "LM Studio Metal"])
def test_unavailable_runtime(name):
    results = {"task1": {name: {"status": "unavailable"}}}
    assert table_rows(results, "task1") == [{
        "runtime": name, "status": "unavailable", "setup_s": None, "model_mib": None,
    }]
