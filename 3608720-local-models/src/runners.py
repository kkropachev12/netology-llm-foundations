"""Runtime adapters for HF MPS, llama.cpp, Ollama and LM Studio."""

from contextlib import AbstractContextManager
from pathlib import Path
from queue import Queue
from threading import Thread
from time import perf_counter, sleep
from uuid import uuid4
import hashlib
import json
import os
import plistlib
import re
import signal
import subprocess

import psutil
import requests

from .metrics import ResourceSampler, generation_metrics, rss_mib
from .lmstudio_cleanup import remove_import, stop_log, stop_new_processes


class TransformersRunner(AbstractContextManager):
    def __init__(self, model_path):
        self.model_path = model_path

    def __enter__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is required for this experiment")
        self.torch = torch
        start = perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, torch_dtype=torch.float16
        ).to("mps").eval()
        torch.mps.synchronize()
        self.load_s = perf_counter() - start
        self.pid = os.getpid()
        self.idle_rss_mib = rss_mib(self.pid)
        return self

    def generate(self, prompt, max_tokens=128):
        tokenizer, torch = self.tokenizer, self.torch
        queue = Queue()

        class TokenStreamer:
            skip_prompt = True

            def put(self, value):
                if self.skip_prompt:
                    self.skip_prompt = False
                    return
                queue.put((perf_counter(), value.flatten().tolist()))

            def end(self):
                queue.put(None)

        def run():
            try:
                with torch.inference_mode():
                    self.model.generate(
                        **inputs, max_new_tokens=max_tokens, do_sample=False,
                        streamer=TokenStreamer(),
                        pad_token_id=tokenizer.eos_token_id,
                    )
            except BaseException as exc:
                queue.put(exc)

        with ResourceSampler(self.pid) as sampler:
            start = perf_counter()
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(text, return_tensors="pt").to("mps")
            worker = Thread(target=run)
            worker.start()
            first, ids = None, []
            while (item := queue.get()) is not None:
                if isinstance(item, BaseException):
                    worker.join()
                    raise item
                timestamp, tokens = item
                if first is None:
                    first = timestamp
                ids.extend(tokens)
            worker.join()
            torch.mps.synchronize()
            end = perf_counter()
        return {
            **generation_metrics(start, first, end, len(ids)),
            **sampler.result(),
            "prompt_tokens": inputs["input_ids"].shape[-1],
            "output": tokenizer.decode(ids, skip_special_tokens=True),
            "token_count_source": "generated token IDs",
            "mps_allocated_mib": torch.mps.current_allocated_memory() / 1024 ** 2,
            "mps_driver_allocated_mib": torch.mps.driver_allocated_memory() / 1024 ** 2,
        }

    def __exit__(self, *exc):
        import gc
        del self.model
        gc.collect()
        self.torch.mps.empty_cache()


class APIRunner(AbstractContextManager):
    def __init__(self, command, url, health, model, tokenizer, log_path, env=None):
        self.command = command
        self.url = url
        self.health = health
        self.model = model
        self.tokenizer = tokenizer
        self.log_path = Path(log_path)
        self.env = env
        self.process = None

    def __enter__(self):
        start = perf_counter()
        self.log = self.log_path.open("w")
        try:
            self.process = subprocess.Popen(
                self.command, stdout=self.log, stderr=subprocess.STDOUT,
                env=self.env, start_new_session=True,
            )
            self.pid = self.process.pid
            deadline = start + 180
            while perf_counter() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Server exited: {self.log_path.read_text()[-4000:]}")
                try:
                    if requests.get(self.health, timeout=1).ok:
                        self.load_s = perf_counter() - start
                        self.idle_rss_mib = rss_mib(self.pid)
                        return self
                except requests.RequestException:
                    pass
                sleep(0.2)
            raise TimeoutError(f"Server failed healthcheck: {self.log_path}")
        except BaseException:
            self.__exit__()
            raise

    def generate(self, prompt, max_tokens=128):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True, "stream_options": {"include_usage": True},
            "temperature": 0, "max_tokens": max_tokens,
        }
        if isinstance(self, LlamaRunner):
            payload["cache_prompt"] = False
        first, parts, usage, finish_reason = None, [], {}, None
        with ResourceSampler(self.pid) as sampler:
            start = perf_counter()
            with requests.post(
                self.url + "/chat/completions", json=payload, stream=True, timeout=180
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(chunk_size=1):
                    if not line.startswith(b"data: "):
                        continue
                    data = line[6:]
                    if data == b"[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise RuntimeError(chunk["error"])
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices", []):
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta", {}).get("content")
                        if delta:
                            if first is None:
                                first = perf_counter()
                            parts.append(delta)
            end = perf_counter()
        output = "".join(parts)
        count = usage.get("completion_tokens")
        source = "API usage"
        if count is None:
            if self.tokenizer is None:
                raise RuntimeError("The server did not return token usage")
            count = len(self.tokenizer.encode(output, add_special_tokens=False))
            source = "HF tokenizer of streamed text"
        return {
            **generation_metrics(start, first, end, count),
            **sampler.result(),
            "prompt_tokens": usage.get("prompt_tokens"),
            "output": output,
            "token_count_source": source,
            "finish_reason": finish_reason,
            **({"prompt_tokens_details": usage["prompt_tokens_details"]}
               if usage.get("prompt_tokens_details") else {}),
        }

    def __exit__(self, *exc):
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.log.close()


class LlamaRunner(APIRunner):
    def __init__(self, model_path, tokenizer, log_path, gpu_layers=99, parallel=1, port=18080):
        base = f"http://127.0.0.1:{port}"
        command = [
            "llama-server", "--host", "127.0.0.1", "--port", str(port),
            "-m", str(model_path), "-ngl", str(gpu_layers),
            "--parallel", str(parallel), "-c", str(2048 * parallel),
            "--alias", "qwen-local", "--no-cache-prompt", "--verbosity", "4",
        ]
        super().__init__(command, base + "/v1", base + "/health",
                         "qwen-local", tokenizer, log_path)

    def startup_memory_log(self):
        return [line for line in self.log_path.read_text().splitlines()
                if re.search(r"buffer|offload|device|memory", line, re.IGNORECASE)][-60:]

    def metal_buffers(self):
        """Reported Metal allocations in llama.cpp's startup log."""
        return [
            {"description": match[0].strip(), "mib": float(match[1])}
            for match in re.findall(
                r"([^\n:]*(?:Metal|MTL\d+)[^\n=]*buffer size)\s*=\s*([\d.]+)\s*MiB",
                self.log_path.read_text()
            )
        ]


class OllamaRunner(APIRunner):
    def __init__(self, model_path, tokenizer, log_path, model_dir, port=11434):
        base = f"http://127.0.0.1:{port}"
        env = {
            **os.environ, "OLLAMA_HOST": f"127.0.0.1:{port}",
            "OLLAMA_MODELS": str(model_dir),
            "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_CONTEXT_LENGTH": "2048",
        }
        super().__init__(["ollama", "serve"], base + "/v1", base + "/api/tags",
                         "qwen-benchmark", tokenizer, log_path, env)
        self.model_path = model_path
        self.base = base

    def __enter__(self):
        super().__enter__()
        self.server_start_s = self.load_s
        try:
            start = perf_counter()
            modelfile = self.log_path.with_name("Modelfile")
            modelfile.write_text(f"FROM {self.model_path}\n"
                                 "PARAMETER num_ctx 2048\n"
                                 "PARAMETER temperature 0\n"
                                 'TEMPLATE """{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n'
                                 '{{ end }}{{ range .Messages }}<|im_start|>{{ .Role }}\n'
                                 '{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n"""\n')
            subprocess.run(["ollama", "create", self.model, "-f", str(modelfile)],
                           check=True, env=self.env, capture_output=True, text=True)
            self.import_s = perf_counter() - start
            start = perf_counter()
            response = requests.post(self.base + "/api/generate", json={
                "model": self.model, "prompt": "", "stream": False, "keep_alive": "10m",
            }, timeout=180)
            response.raise_for_status()
            self.load_s = perf_counter() - start
            self.idle_rss_mib = rss_mib(self.pid)
            self.loaded_models = requests.get(self.base + "/api/ps", timeout=10).json()
            return self
        except BaseException:
            self.__exit__()
            raise


class LMStudioRunner(APIRunner):
    app = Path("/Applications/LM Studio.app")
    cli = app / "Contents/Resources/app/.webpack/lms"

    def __init__(self, model_path, log_path, port=1234):
        base = f"http://127.0.0.1:{port}/v1"
        command = [str(self.cli), "server", "start", "--port", str(port), "--bind", "127.0.0.1"]
        super().__init__(command, base, base + "/models", f"qwen-benchmark-{uuid4().hex}", None, log_path)
        self.port = port
        self.model_path = Path(model_path)
        self.model_file = f"Qwen/Qwen2.5-0.5B-Instruct-GGUF/{self.model_path.name}"
        self.imported_path = Path.home() / ".lmstudio/models" / self.model_file
        self.log_process = None
        self.log = None
        self.imported = False
        self.import_dirs = []
        self.server_started = False
        self.load_identifier = None

    @classmethod
    def version(cls):
        with (cls.app / "Contents/Info.plist").open("rb") as file:
            return plistlib.load(file)["CFBundleShortVersionString"]

    def _cli(self, *args, check=True):
        result = subprocess.run([str(self.cli), *args], capture_output=True, text=True, timeout=180)
        if check and result.returncode:
            raise RuntimeError(f"lms {args[0]} failed: {result.stdout}{result.stderr}")
        return result

    def _processes(self):
        prefixes = (str(self.app) + "/", str(Path.home() / ".lmstudio") + "/")
        return [process for process in psutil.process_iter(["exe"])
                if (process.info["exe"] or "").startswith(prefixes)]

    def _server_status(self):
        return json.loads(self._cli("server", "status", "--json").stdout)

    def _start_server(self):
        status = self._server_status()
        if status["running"]:
            if status["port"] != self.port:
                raise RuntimeError(f"LM Studio is already serving on port {status['port']}")
            self.server_start_s = 0.0
            return
        start = perf_counter()
        try:
            subprocess.run(self.command, check=True, capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.SubprocessError) as exc:
            try:
                status = self._server_status()
                self.server_started = status["running"] and status.get("port") == self.port
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as status_error:
                exc.add_note(f"Could not check LM Studio server after startup failure: {status_error}")
            raise
        self.server_started = True
        self.server_start_s = perf_counter() - start

    def __enter__(self):
        self.preexisting_pids = {process.pid for process in self._processes()}
        try:
            self._start_server()
            root = str(self.app / "Contents/MacOS/LM Studio")
            self.pid = next(process.pid for process in self._processes() if process.info["exe"] == root)
            start = perf_counter()
            self.imported = not (self.imported_path.exists() or self.imported_path.is_symlink())
            if self.imported:
                self.import_dirs = [parent for parent in self.imported_path.parents[:2] if not parent.exists()]
                self._cli("import", str(self.model_path), "--copy", "--user-repo",
                          "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "-y")
            deadline = perf_counter() + 30
            while perf_counter() < deadline:
                available = json.loads(self._cli("ls", "--json").stdout)
                indexed = next((row for row in available if row["path"] == self.model_file), None)
                if indexed:
                    self.model_key = indexed["modelKey"]
                    break
                sleep(0.2)
            else:
                raise RuntimeError(f"LM Studio did not index {self.model_file}")
            self.import_s = perf_counter() - start
            with self.imported_path.open("rb") as imported, self.model_path.open("rb") as original:
                self.model_sha256 = hashlib.file_digest(original, "sha256").hexdigest()
                if hashlib.file_digest(imported, "sha256").hexdigest() != self.model_sha256:
                    raise RuntimeError("The imported GGUF differs from the benchmark file")
            self.log = self.log_path.open("w")
            self.log_process = subprocess.Popen(
                [str(self.cli), "log", "stream", "--source", "runtime"],
                stdout=self.log, stderr=subprocess.STDOUT,
            )
            sleep(0.5)
            start = perf_counter()
            # Retain the unique identifier even if the load CLI times out.
            self.load_identifier = self.model
            loaded = self._cli("load", self.model_key, "--context-length", "2048",
                               "--gpu", "max", "--parallel", "1", "--identifier", self.model, "-y")
            self.load_s = perf_counter() - start
            output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", loaded.stdout + loaded.stderr)
            self.load_output = "\n".join(output.strip().splitlines()[-3:])
            self.loaded_models = json.loads(self._cli("ps", "--json").stdout)
            if not any(row["identifier"] == self.model and row["path"] == self.model_file
                       for row in self.loaded_models):
                raise RuntimeError("LM Studio loaded an unexpected model")
            response = requests.get(self.health, timeout=10)
            response.raise_for_status()
            self.api_models = response.json()
            if self.model not in {row["id"] for row in self.api_models["data"]}:
                raise RuntimeError("Loaded model is missing from the OpenAI-compatible endpoint")
            self.idle_rss_mib = rss_mib(self.pid)
            return self
        except BaseException:
            self.__exit__()
            raise

    def startup_memory_log(self):
        return [line for line in self.log_path.read_text().splitlines()
                if re.search(r"metal|offload|device|buffer", line, re.IGNORECASE)][-60:]

    def cache_log(self):
        return [line for line in self.log_path.read_text().splitlines()
                if re.search(r"cache|prompt eval", line, re.IGNORECASE)][-30:]

    def __exit__(self, *exc):
        try:
            stop_log(self.log_process, self.log)
        finally:
            try:
                try:
                    if self.load_identifier and any(p.pid == self.pid for p in self._processes()):
                        self._cli("unload", self.load_identifier, check=False)
                finally:
                    if self.server_started:
                        self._cli("server", "stop", check=False)
            finally:
                try:
                    stop_new_processes(self._processes(), self.preexisting_pids)
                finally:
                    if self.imported:
                        remove_import(self.imported_path, self.import_dirs)
