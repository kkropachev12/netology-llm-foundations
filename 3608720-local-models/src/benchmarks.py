"""Run the four experiments in stages; only one GGUF is retained at a time.

From the practice directory: python -m src.benchmarks
"""

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile

import requests
from time import perf_counter

from huggingface_hub import hf_hub_download, snapshot_download

from .downloads import range_download
from .metrics import average_runs, degradation_ratio, process_tree, render_charts, stress_test
from .runners import LlamaRunner, LMStudioRunner, OllamaRunner, TransformersRunner


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RESULTS = REPORTS / "benchmark_results.json"
HF_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = """Представь, что ты инженер небольшой команды, которая хочет запустить локальную
языковую модель для внутренних задач. Команда работает на ноутбуках с ограниченной
памятью, а данные должны оставаться локальными. Нужны быстрые ответы сотрудникам
и черновики технических текстов.
Опиши практический план внедрения. Укажи, как выбрать размер модели, оценить
время до первого токена и скорость генерации, проверить качество на
репрезентативных задачах и организовать локальный API. Объясни, как измерить
потребление ресурсов и решить, когда стоит использовать GPU. Поясни компромиссы при квантизации весов. Ответь структурированным списком на русском языке."""
LONG_PROMPT = """Прочитай описание проекта и составь краткий план проверки его производительности.
""" + "\n".join([
    "Команда обслуживает внутреннюю базу знаний, содержащую инструкции, справочники и ответы на частые вопросы. "
    "Доступ к части материалов имеют только определённые сотрудники; ответы должны учитывать права доступа и дату документа.",
    "Первый сценарий связан с короткими запросами, которые поступают нерегулярно. Второй сценарий включает длинные описания "
    "инцидентов и требует аккуратно выделять факты, сроки и ответственных лиц. Желательно сохранять ссылки на исходные документы.",
    "Локальный сервер выполняет генерацию на устройстве с ограниченной памятью. Одновременно могут поступать запросы от нескольких "
    "пользователей. При недостатке памяти увеличивается задержка, а длительные ответы затрудняют обработку коротких запросов.",
    "Для оценки качества нужно заранее подготовить эталонные задания. В набор следует включить простые и сложные вопросы, "
    "неполные формулировки, противоречащие друг другу документы и вопросы, ответов на которые нет в базе знаний.",
    "Отдельно требуется проверить скорость. Измерения должны включать время от отправки запроса до первого токена и "
    "до завершения ответа, количество сгенерированных токенов, среднюю и девяносто пятый процентиль задержки.",
    "Важно фиксировать параметры запуска, размер модели, формат весов, количество рабочих процессов и конфигурацию устройства. "
    "При сравнении моделей следует применять одинаковые запросы и ограничивать максимальную длину ответа.",
    "Результаты эксперимента понадобятся разработчикам для повторной проверки после обновления модели. "
    "Нужно сохранить исходные ответы, отдельные замеры и агрегированные показатели, а также указать ограничения исследования.",
    "Система должна оставаться доступной во время нагрузки. Следует отдельно оценить последовательные и параллельные запросы, "
    "учесть инициализацию сервера, повторное использование загруженных весов и кэширование префиксов.",
]) + "\nПеречисли наиболее важные шаги в порядке выполнения и объясни, что измерять."
QUALITY_QUANT = {
    "logic": "У Анны, Бориса и Веры по одной разной профессии: врач, учитель, инженер. Анна не врач. Борис не учитель и не врач. Кто кем работает? Объясни ход решения.",
    "code": "Напиши функцию Python unique_order(items), которая удаляет повторы хешируемых элементов, сохраняя порядок первого появления. Пример: [3, 1, 3, 2, 1] -> [3, 1, 2]. Укажи сложность.",
    "summary": "Перескажи в двух предложениях, сохранив факты: В 2024 году библиотека запустила электронную выдачу книг. За первый год зарегистрировались 1200 читателей. Число визитов в здание снизилось на 15%, но общее число выданных книг выросло на 20%. Руководство решило сохранить оба формата.",
}
QUALITY_SIZE = {
    "logic": QUALITY_QUANT["logic"],
    "math": "Товар стоил 2400 рублей. Цену снизили на 25%, затем новую цену повысили на 20%. Какова итоговая цена и на сколько процентов она отличается от исходной? Покажи расчёты.",
    "code": QUALITY_QUANT["code"],
    "explanation": "Объясни начинающему разработчику механизм attention в трансформере. Опиши роли query, key и value, вычисление весов и зачем нужна маска в авторегрессионной модели.",
}
STRESS_PROMPT = "Объясни кратко, зачем при запуске локальной языковой модели измерять время до первого токена, скорость генерации и потребление памяти. Приведи три конкретных примера."


def save(results):
    REPORTS.mkdir(exist_ok=True)
    temporary = RESULTS.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    temporary.replace(RESULTS)


def download_gguf(work, size, quant, workers=0):
    name = f"qwen2.5-{size.lower()}-instruct-{quant.lower()}.gguf"
    folder = work / "gguf"
    start = perf_counter()
    repo = f"Qwen/Qwen2.5-{size.upper()}-Instruct-GGUF"
    path = folder / name
    prefetch_key = quant.split("_")[0].lower() if size == "0.5B" else size.lower()
    marker = work / f"{prefetch_key}_download.json"
    prefetch_folder = work / f"prefetch-{prefetch_key}"
    if (prefetch_folder / name).is_file() and marker.is_file():
        folder.mkdir(exist_ok=True)
        (prefetch_folder / name).replace(path)
        prefetch_folder.rmdir()
    if workers:
        path, download_s = range_download(repo, name, folder, workers)
    else:
        path = Path(hf_hub_download(repo, name, local_dir=folder))
        download_s = perf_counter() - start
    if marker.exists():
        download_s = json.loads(marker.read_text())["download_s"]
        marker.unlink()
    return path, download_s, path.stat().st_size / 1024 ** 2


def describe(runner, download_s, model_mib):
    row = {
        "load_s": runner.load_s, "download_s": download_s, "model_mib": model_mib,
        "idle_rss_mib": runner.idle_rss_mib,
    }
    if isinstance(runner, LlamaRunner):
        row["metal_buffers"] = runner.metal_buffers()
        row["startup_memory_log"] = runner.startup_memory_log()
        row["command"] = runner.command
    return row


def quality(runner, prompts):
    return {name: {"prompt": prompt, **runner.generate(prompt, max_tokens=256)}
            for name, prompt in prompts.items()}


def runtime_result(runner, download_s, model_mib, api, install_note, extra_setup_s=0):
    runs = [runner.generate(PROMPT) for _ in range(3)]
    return {
        **describe(runner, download_s, model_mib),
        "status": "measured", "openai_api": api, "install_note": install_note,
        "setup_s": download_s + runner.load_s + extra_setup_s,
        "runs": runs, "average": average_runs(runs),
    }


def lmstudio_stage(work, results, workers=0, brew_install_s=None):
    if results["task1"].get("LM Studio Metal", {}).get("status") == "ok":
        return
    path, download_s, model_mib = download_gguf(work, "0.5B", "Q4_K_M", workers)
    if path.stat().st_size != 491400032:
        raise ValueError(f"Unexpected Q4_K_M file size: {path.stat().st_size} bytes")
    version = LMStudioRunner.version()
    install_note = f"LM Studio {version}; brew install --cask lm-studio"
    if brew_install_s is not None:
        install_note += f" ({brew_install_s:g} с)"
    install_note += (f"; Python {platform.python_version()}; импорт того же GGUF, "
                     "контекст 2048, полная выгрузка слоёв на Metal, один слот. ")
    with LMStudioRunner(path, work / "lmstudio.log") as runner:
        backend = next(process for process in process_tree(runner.pid)
                       if Path(process.exe()).name == "llama-server")
        engine = Path(backend.exe()).parent.name
        args = backend.cmdline()
        flags = {flag: args[args.index(flag) + 1]
                 for flag in ("--n-gpu-layers", "--ctx-size", "--parallel")}
        if "metal" not in engine or int(flags["--n-gpu-layers"]) <= 0:
            raise RuntimeError(f"Expected Metal GPU offload, got {engine}: {flags}")
        row = runtime_result(runner, download_s, model_mib, True, install_note,
                             runner.server_start_s + runner.import_s)
        row.update(status="ok", api_url=runner.url, import_s=runner.import_s,
                   server_start_s=runner.server_start_s, loaded_models=runner.loaded_models,
                   api_models=runner.api_models, load_output=runner.load_output,
                   model_sha256=runner.model_sha256, model_file=runner.model_file,
                   startup_memory_log=runner.startup_memory_log(), cache_log=runner.cache_log(),
                   gpu_offload={"engine": engine, "flags": flags})
        prompt_eval = [int(tokens) for tokens in re.findall(
            r"prompt eval time = .*?/\s*(\d+) tokens", "\n".join(row["cache_log"])
        )]
        row["prompt_eval_tokens"] = prompt_eval
        if len(prompt_eval) == 3 and max(prompt_eval[1:]) < prompt_eval[0]:
            row["install_note"] += f"Кэш промпта подтверждён журналом: вычислено токенов {prompt_eval}."
        else:
            row["install_note"] += "Повторные запросы могут использовать кэш промпта."
        print(f"LM Studio: {row['average']['tokens_per_s']:.2f} ток/с", flush=True)
    results["task1"].pop("LM Studio", None)
    results["task1"]["LM Studio Metal"] = row
    results["environment"]["lm_studio_version"] = version
    if brew_install_s is not None:
        results["environment"]["lm_studio_brew_install_s"] = brew_install_s
    save(results)
    shutil.rmtree(work / "gguf")


def hf_stage(work, results, workers=0):
    model_path = work / "hf"
    start = perf_counter()
    patterns = ["*.json", "*.txt", "*.jinja"]
    if not workers:
        patterns.append("*.safetensors")
    snapshot_download(HF_REPO, local_dir=model_path, allow_patterns=patterns)
    if workers:
        prefix = next(model_path.glob(".cache/huggingface/download/*.incomplete"), None)
        range_download(HF_REPO, "model.safetensors", model_path, workers, prefix=prefix)
    download_s = perf_counter() - start
    model_mib = sum(p.stat().st_size for p in model_path.glob("*.safetensors")) / 1024 ** 2
    if (work / "hf_download.json").is_file():
        download_s = json.loads((work / "hf_download.json").read_text())["download_s"]
    with TransformersRunner(model_path) as runner:
        results["task1"]["transformers MPS"] = runtime_result(
            runner, download_s, model_mib, False, "Пакеты уже установлены в local-env"
        )
    save(results)
    # Retain tokenizer only; release weights before any GGUF downloads.
    for file in model_path.glob("*.safetensors"):
        file.unlink()
    gc.collect()


def llama_small(work, results, tokenizer, workers=0, quantizations=("Q4_K_M", "Q5_K_M", "Q8_0")):
    for quant in quantizations:
        if quant in results["task2"] and (quant != "Q4_K_M" or (
            results["task1"].get("Ollama Metal", {}).get("status") == "measured"
            and "0.5B" in results["task4"]
        )):
            continue
        path, download_s, model_mib = download_gguf(work, "0.5B", quant, workers)
        print(f"0.5B {quant}: {model_mib:.1f} MiB", flush=True)
        with LlamaRunner(path, tokenizer, work / "llama.log") as runner:
            if quant == "Q4_K_M":
                results["task1"]["llama.cpp Metal"] = runtime_result(
                    runner, download_s, model_mib, True, "brew install llama.cpp"
                )
                save(results)
            row = describe(runner, download_s, model_mib)
            results["task2"][quant] = {
                **row, "performance": runner.generate(LONG_PROMPT),
                "quality": quality(runner, QUALITY_QUANT),
            }
            if quant == "Q4_K_M":
                results["task4"]["0.5B"] = {
                    **row, "performance": runner.generate(PROMPT),
                    "quality": quality(runner, QUALITY_SIZE),
                }
        save(results)
        if quant == "Q4_K_M":
            try:
                with OllamaRunner(path, tokenizer, work / "ollama.log", work / "ollama") as runner:
                    results["task1"]["Ollama Metal"] = {
                        **runtime_result(runner, download_s, model_mib, True,
                                         "brew install ollama; импорт того же GGUF", runner.import_s + runner.server_start_s),
                        "import_s": runner.import_s, "server_start_s": runner.server_start_s,
                        "loaded_models": runner.loaded_models,
                    }
            except (OSError, RuntimeError, requests.RequestException, subprocess.SubprocessError) as exc:
                results["task1"]["Ollama Metal"] = {
                    "status": "failed", "error": str(exc),
                    "stderr": getattr(exc, "stderr", None),
                    "log_tail": (work / "ollama.log").read_text()[-3000:]
                    if (work / "ollama.log").exists() else "",
                }
            finally:
                shutil.rmtree(work / "ollama", ignore_errors=True)
            save(results)
        shutil.rmtree(work / "gguf")


def larger_models(work, results, tokenizer, workers=0, sizes=("1.5B", "3B")):
    for size in sizes:
        if size in results["task4"] and (size != "1.5B" or len(results["task3"]) == 2):
            continue
        path, download_s, model_mib = download_gguf(work, size, "Q4_K_M", workers)
        print(f"{size} Q4_K_M: {model_mib:.1f} MiB", flush=True)
        with LlamaRunner(path, tokenizer, work / "llama.log") as runner:
            results["task4"][size] = {
                **describe(runner, download_s, model_mib),
                "performance": runner.generate(PROMPT),
                "quality": quality(runner, QUALITY_SIZE),
            }
        save(results)
        if size == "1.5B":
            for device, gpu_layers in (("CPU", 0), ("Metal", 99)):
                with LlamaRunner(path, tokenizer, work / "llama.log",
                                 gpu_layers=gpu_layers, parallel=5) as runner:
                    row = {**describe(runner, download_s, model_mib),
                           "performance": runner.generate(PROMPT)}
                    generate = lambda prompt: runner.generate(prompt, max_tokens=80)
                    row["sequential"] = stress_test(generate, STRESS_PROMPT, 10)
                    row["parallel"] = stress_test(generate, STRESS_PROMPT, 5, parallel=True)
                    row["degradation_ratio"] = degradation_ratio(
                        row["sequential"]["summary"], row["parallel"]["summary"]
                    )
                    results["task3"][device] = row
                save(results)
        shutil.rmtree(work / "gguf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, help="Optional dedicated temporary staging folder")
    parser.add_argument("--resume", action="store_true", help="Keep completed measurements")
    parser.add_argument("--stage", choices=("all", "hf", "small", "large", "lmstudio"), default="all")
    parser.add_argument("--quant", choices=("Q4_K_M", "Q5_K_M", "Q8_0"), help="Run one small-model quantization")
    parser.add_argument("--size", choices=("1.5B", "3B"), help="Run one larger model")
    parser.add_argument("--range-workers", type=int, default=0, help="Optional verified parallel HTTP range downloads")
    parser.add_argument("--brew-install-s", type=float, help="Measured combined Homebrew installation time")
    parser.add_argument("--lm-studio-brew-install-s", type=float, help="Measured LM Studio installation time")
    args = parser.parse_args()
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="netology-models-"))
    work.mkdir(exist_ok=True)
    results = {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "hardware": "Apple M3 Pro, 18 GiB unified memory",
                        "llama_cpp_version": subprocess.getoutput("llama-server --version"),
                        "ollama_version": subprocess.getoutput("ollama --version"),
                        "brew_install_combined_s": args.brew_install_s},
        "task1": {"LM Studio": {
            "status": "unavailable", "openai_api": True,
            "api_url": "http://localhost:1234/v1",
            "install_note": "Замер ещё не выполнен.",
        }},
        "task2": {}, "task3": {}, "task4": {},
        "prompts": {"task1": PROMPT, "long": LONG_PROMPT, "stress": STRESS_PROMPT,
                    "quality_quant": QUALITY_QUANT, "quality_size": QUALITY_SIZE},
    }
    try:
        if args.resume and RESULTS.exists():
            results = json.loads(RESULTS.read_text())
        if args.stage == "lmstudio":
            lmstudio_stage(work, results, args.range_workers, args.lm_studio_brew_install_s)
            render_charts(results, REPORTS)
            return
        import torch
        import transformers
        from transformers import AutoTokenizer

        results["environment"].update(torch_version=torch.__version__, transformers_version=transformers.__version__,
                                      mps_available=torch.backends.mps.is_available())
        results["environment"]["download_method"] = (
            f"HF verified HTTP ranges, {args.range_workers} workers" if args.range_workers
            else "huggingface_hub"
        )
        if args.stage in ("all", "hf") and "transformers MPS" not in results["task1"]:
            hf_stage(work, results, args.range_workers)
        snapshot_download(HF_REPO, local_dir=work / "hf",
                          allow_patterns=["*.json", "*.txt", "*.jinja"])
        tokenizer = AutoTokenizer.from_pretrained(work / "hf")
        results["prompt_token_counts"] = {
            "task1": len(tokenizer.encode(PROMPT)),
            "long": len(tokenizer.encode(LONG_PROMPT)),
            "stress": len(tokenizer.encode(STRESS_PROMPT)),
        }
        assert results["prompt_token_counts"]["long"] >= 500
        save(results)
        if args.stage in ("all", "small"):
            quantizations = (args.quant,) if args.quant else ("Q4_K_M", "Q5_K_M", "Q8_0")
            llama_small(work, results, tokenizer, args.range_workers, quantizations)
        if args.stage in ("all", "large"):
            sizes = (args.size,) if args.size else ("1.5B", "3B")
            larger_models(work, results, tokenizer, args.range_workers, sizes)
        if args.stage == "all":
            lmstudio_stage(work, results, args.range_workers, args.lm_studio_brew_install_s)
        save(results)
        render_charts(results, REPORTS)
    finally:
        # The work directory is dedicated to generated model files and logs.
        cleanup = ("hf", "gguf", "ollama") if args.stage == "all" or args.work_dir is None else (
            ("hf",) if args.stage == "hf" else ("gguf", "ollama")
        )
        for name in cleanup:
            shutil.rmtree(work / name, ignore_errors=True)
        markers = ["llama.log", "ollama.log", "lmstudio.log", "Modelfile"]
        if args.stage in ("all", "hf"):
            markers.append("hf_download.json")
        if args.stage in ("all", "small", "lmstudio"):
            markers.append("q4_download.json")
        for name in markers:
            (work / name).unlink(missing_ok=True)
        if not any(work.iterdir()):
            work.rmdir()


if __name__ == "__main__":
    main()
