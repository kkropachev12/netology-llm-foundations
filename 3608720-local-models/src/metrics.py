"""Measurement and reporting helpers for local model inference."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from statistics import mean
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil


MIB = 1024 ** 2


def process_tree(pid):
    root = psutil.Process(pid)
    return [root, *root.children(recursive=True)]


def rss_mib(pid):
    total = 0
    for process in process_tree(pid):
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / MIB


class ResourceSampler(AbstractContextManager):
    """Sample process-tree CPU and RSS, including server worker processes.

    CPU percentages use psutil's per-core convention (100% = one logical core).
    RSS on Apple Silicon describes resident unified memory, not dedicated VRAM.
    Summing worker RSS can count shared mappings more than once.
    """

    def __init__(self, pid, interval=0.1):
        self.pid = pid
        self.interval = interval
        self.stop = Event()
        self.samples = []
        self.processes = {}
        self.thread = Thread(target=self._run, daemon=True)

    def _sample(self):
        rss, cpu = 0, 0.0
        for process in process_tree(self.pid):
            try:
                if process.pid not in self.processes:
                    self.processes[process.pid] = process
                    process.cpu_percent()
                else:
                    cpu += self.processes[process.pid].cpu_percent()
                rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        self.samples.append((cpu, rss / MIB))

    def _run(self):
        while not self.stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self._sample()

    def result(self):
        cpu = [sample[0] for sample in self.samples[1:]]
        return {
            "cpu_mean_percent": mean(cpu) if cpu else 0.0,
            "rss_peak_mib": max(sample[1] for sample in self.samples),
            "sample_count": len(self.samples),
        }


def generation_metrics(start, first, end, output_tokens):
    if first is None or not output_tokens:
        raise ValueError("No streamed output")
    elapsed = end - start
    if not start <= first <= end or elapsed <= 0:
        raise ValueError("Invalid measurement timestamps")
    return {
        "ttft_s": first - start,
        "total_s": elapsed,
        "output_tokens": output_tokens,
        "tokens_per_s": output_tokens / elapsed,
    }


def average_runs(runs):
    fields = ("ttft_s", "total_s", "output_tokens", "tokens_per_s",
              "cpu_mean_percent", "rss_peak_mib")
    return {field: mean(run[field] for run in runs) for field in fields}


def stress_summary(runs, wall_s):
    if not runs or wall_s <= 0:
        raise ValueError("Stress results must include requests and positive wall time")
    latencies = [run["total_s"] for run in runs]
    return {
        "requests": len(runs),
        "wall_s": wall_s,
        "mean_latency_s": mean(latencies),
        "p95_latency_s": float(np.percentile(latencies, 95)),
        "requests_per_s": len(runs) / wall_s,
        "tokens_per_s": sum(run["output_tokens"] for run in runs) / wall_s,
    }


def stress_test(generate, prompt, count, parallel=False):
    start = perf_counter()
    if parallel:
        with ThreadPoolExecutor(max_workers=count) as executor:
            runs = list(executor.map(generate, [prompt] * count))
    else:
        runs = [generate(prompt) for _ in range(count)]
    return {"runs": runs, "summary": stress_summary(runs, perf_counter() - start)}


def degradation_ratio(sequential, parallel):
    """Parallel request mean latency divided by sequential mean latency."""
    return parallel["mean_latency_s"] / sequential["mean_latency_s"]


def table_rows(results, task):
    if task == "task1":
        rows = []
        for name in ("transformers MPS", "llama.cpp Metal", "Ollama Metal", "LM Studio Metal", "LM Studio"):
            row = results[task].get(name)
            if row is not None:
                rows.append({"runtime": name, "status": row["status"],
                             "setup_s": row.get("setup_s"), "model_mib": row.get("model_mib"),
                             **row.get("average", {})})
        return rows
    if task in ("task2", "task4"):
        return [
            {"model": name, "load_s": row["load_s"], "model_mib": row["model_mib"],
             **{key: row["performance"][key] for key in
                ("ttft_s", "total_s", "tokens_per_s", "rss_peak_mib", "cpu_mean_percent")}}
            for name, row in results[task].items()
        ]
    if task == "task3":
        return [
            {"device": name, **{key: row["performance"][key] for key in
                ("ttft_s", "total_s", "tokens_per_s", "rss_peak_mib", "cpu_mean_percent")},
             "degradation_ratio": row["degradation_ratio"],
             **{f"{mode}_{key}": row[mode]["summary"][key]
                for mode in ("sequential", "parallel")
                for key in ("mean_latency_s", "p95_latency_s", "requests_per_s", "tokens_per_s")}}
            for name, row in results[task].items()
        ]
    raise ValueError(f"Unknown task: {task}")


def render_charts(results, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    chart_specs = [
        ("task1", "tokens_per_s", "Скорость локальных рантаймов", "Токенов/с", "runtimes.png"),
        ("task2", "tokens_per_s", "Влияние квантизации на скорость", "Токенов/с", "quantization_speed.png"),
        ("task2", "rss_peak_mib", "Влияние квантизации на RAM", "RSS, МиБ", "quantization_memory.png"),
        ("task3", "tokens_per_s", "CPU и Metal", "Токенов/с", "devices.png"),
        ("task3", "degradation_ratio", "Рост задержки при параллельных запросах", "Отношение задержек", "stress.png"),
        ("task4", "tokens_per_s", "Размер модели → скорость", "Токенов/с", "model_size_speed.png"),
        ("task4", "rss_peak_mib", "Размер модели → ресурсы", "RSS, МиБ", "model_size_memory.png"),
    ]
    paths = []
    for task, metric, title, ylabel, filename in chart_specs:
        if task not in results:
            continue
        rows = [row for row in table_rows(results, task) if row.get(metric) is not None]
        if not rows:
            continue
        label = {"task1": "runtime", "task3": "device"}.get(task, "model")
        values = [row[metric] for row in rows]
        fig, ax = plt.subplots(figsize=(8, 4))
        if task == "task4":
            sizes = [float(row[label].removesuffix("B")) for row in rows]
            ax.plot(sizes, values, "o-", color="#3479a8")
            ax.set(xticks=sizes, xlabel="Параметры модели, млрд")
            for size, value in zip(sizes, values):
                ax.annotate(f"{value:.2f}", (size, value), xytext=(0, 6),
                            textcoords="offset points", ha="center")
        else:
            bars = ax.bar([row[label] for row in rows], values, color="#3479a8")
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=title, ylabel=ylabel, ylim=(0, max(values) * 1.16))
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        path = directory / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths
