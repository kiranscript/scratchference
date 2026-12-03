"""Headline benchmark (#39): scratchference FP16 vs llama.cpp NVFP4/IQ4_NL in one 2xT4 session."""

import argparse
import dataclasses
import hashlib
import html
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from scratchference.config import Config
from scratchference.generation import Sampling, generate
from scratchference.loading import Model, Placement, load_model

LLAMACPP_RELEASE = "b12887"
LLAMACPP_COMMIT = "e89795bf78b5642f851d208c18e80de01eabbc3a"
PRE_SPEC_CODE_LINES = 1379
FLOOR_DECODE_TPS = 10.0
LLAMACPP_CUDA_ASSETS = (
    (
        "llama-b12887-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "https://github.com/ggml-org/llama.cpp/releases/download/b12887/llama-b12887-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "0093f3cfd7d5151dfb840f91577c46a12b35adfa8ce516b6b43892c9924d23eb",
    ),
    (
        "cudart-llama-b12887-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "https://github.com/ggml-org/llama.cpp/releases/download/b12887/cudart-llama-b12887-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "818722a0c4204444997da2ceb7384b3d1e395434cc861eddd464ed04bfac4039",
    ),
)
LLAMACPP_CPU_ASSETS = (
    (
        "llama-b12887-bin-ubuntu-x64.tar.gz",
        "https://github.com/ggml-org/llama.cpp/releases/download/b12887/llama-b12887-bin-ubuntu-x64.tar.gz",
        "f4c45856f2afe0505333cd04893526c506ba76b90a98a32ce56319cfb517b620",
    ),
)
GGUF_REPO = "ggml-org/Inkling-2-Mini-GGUF"
GGUF_REVISION = "0bdc580634ceac4c4d921f452777bf44228de9af"
GGUF_MODELS: tuple[tuple[str, str], ...] = (
    ("llamacpp_nvfp4", "Inkling-2-Mini-NVFP4.gguf"),
    ("llamacpp_iq4_nl", "Inkling-2-Mini-IQ4_NL.gguf"),
)


def llama_bench_args(
    binary: str | Path,
    model_path: str | Path,
    *,
    prompt_len: int = 128,
    gen_len: int = 32,
    reps: int = 1,
    on_gpu: bool = True,
) -> list[str]:
    """Build `llama-bench` CLI arguments (uses `-ts 1/3` because commas delimit sweeps in llama-bench)."""
    gpu_flags = ["-ngl", "99", "-sm", "layer", "-ts", "1/3"] if on_gpu else ["-ngl", "0"]
    return [str(binary), "-m", str(model_path), "-p", str(prompt_len), "-n", str(gen_len), "-r", str(reps), *gpu_flags, "-o", "json"]


def llama_server_args(
    binary: str | Path,
    model_path: str | Path,
    *,
    ctx_size: int,
    port: int,
    on_gpu: bool = True,
) -> list[str]:
    """Build `llama-server` CLI arguments with `-ngl 99 -sm layer -ts 1,3` on 2xT4."""
    gpu_flags = ["-ngl", "99", "-sm", "layer", "-ts", "1,3"] if on_gpu else ["-ngl", "0"]
    return [str(binary), "-m", str(model_path), "-c", str(ctx_size), "-np", "1", *gpu_flags, "--host", "127.0.0.1", "--port", str(port)]


def llama_completion_payload(prompt_ids: Sequence[int], max_new_tokens: int) -> dict:
    """Build `/completion` JSON request passing exact token ids (no BOS) and greedy decoding."""
    return {
        "prompt": [int(t) for t in prompt_ids],
        "n_predict": int(max_new_tokens),
        "temperature": 0.0,
        "top_k": 1,
        "ignore_eos": True,
        "cache_prompt": False,
        "return_tokens": True,
    }


def parse_llama_bench_output(raw_stdout: str) -> dict[str, dict]:
    """Parse `llama-bench -o json` output into `pp` (prompt) and `tg` (generation) entries."""
    rows = json.loads(raw_stdout)
    if not isinstance(rows, list) or not rows:
        raise ValueError("llama-bench JSON output is empty or not a list")
    parsed: dict[str, dict] = {}
    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        entry = {
            "n_tokens": n_prompt if n_prompt > 0 else n_gen,
            "tokens_per_second": float(row["avg_ts"]),
            "stddev_ts": float(row.get("stddev_ts", 0.0)),
            "avg_ns": int(row.get("avg_ns", 0)),
            "samples_ts": [float(v) for v in row.get("samples_ts", [])],
        }
        if n_prompt > 0 and n_gen == 0:
            parsed["pp"] = entry
        elif n_gen > 0 and n_prompt == 0:
            parsed["tg"] = entry
    if "pp" not in parsed or "tg" not in parsed:
        raise ValueError(f"llama-bench output missing pp or tg rows: {list(parsed)}")
    return parsed


def parse_llama_completion_response(
    payload: dict,
    *,
    expected_prompt_tokens: int,
    expected_new_tokens: int,
) -> dict:
    """Parse `/completion` JSON response and verify no extra BOS token was added."""
    evaluated = int(payload["tokens_evaluated"])
    if evaluated != expected_prompt_tokens:
        raise ValueError(
            f"tokens_evaluated mismatch: expected {expected_prompt_tokens} (no extra BOS), got {evaluated}"
        )
    predicted = int(payload["tokens_predicted"])
    if predicted != expected_new_tokens:
        raise ValueError(f"tokens_predicted mismatch: expected {expected_new_tokens}, got {predicted}")
    timings = payload["timings"]
    prompt_ms = float(timings["prompt_ms"])
    predicted_ms = float(timings["predicted_ms"])
    prompt_tps = float(timings["prompt_per_second"])
    decode_tps = float(timings["predicted_per_second"]) if predicted > 1 else None
    tokens = [int(t) for t in payload.get("tokens", [])]
    return {
        "prompt_tokens": evaluated,
        "new_tokens": predicted,
        "prefill_seconds": round(prompt_ms / 1000.0, 4),
        "decode_seconds": round(predicted_ms / 1000.0, 4),
        "prefill_tokens_per_second": prompt_tps,
        "decode_tokens_per_second": decode_tps,
        "token_ids": tokens,
    }


def parse_nvidia_smi_csv(stdout: str) -> dict[int, int]:
    """Parse `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits` into `{gpu: mib}`."""
    usage: dict[int, int] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        gpu_str, mem_str = (part.strip() for part in stripped.split(",", 1))
        usage[int(gpu_str)] = int(float(mem_str))
    return usage


def _query_nvidia_smi() -> dict[int, int]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return parse_nvidia_smi_csv(proc.stdout)


class GpuMemoryMonitor:
    """Background `nvidia-smi` sampler recording peak VRAM (MiB) per GPU over a measurement window."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        sample_fn: Callable[[], dict[int, int]] = _query_nvidia_smi,
        interval_s: float = 0.15,
    ):
        self.enabled = enabled
        self._sample_fn = sample_fn
        self._interval_s = interval_s
        self._lock = threading.Lock()
        self._peaks: dict[int, int] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_once(self) -> None:
        if not self.enabled:
            return
        try:
            reading = self._sample_fn()
        except Exception:
            return
        with self._lock:
            for gpu, mib in reading.items():
                self._peaks[gpu] = max(self._peaks.get(gpu, 0), mib)

    def reset_peaks(self) -> None:
        with self._lock:
            self._peaks.clear()
        self.sample_once()

    def peak_list(self) -> list[dict] | None:
        if not self.enabled:
            return None
        self.sample_once()
        with self._lock:
            if not self._peaks:
                return None
            return [
                {"gpu": gpu, "vram_mib": self._peaks[gpu], "vram_gib": round(self._peaks[gpu] / 1024.0, 3)}
                for gpu in sorted(self._peaks)
            ]

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self._interval_s)

    def __enter__(self) -> "GpuMemoryMonitor":
        if self.enabled:
            self.sample_once()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def build_prompt_ids(chat, passage_text: str, prompt_lengths: Sequence[int]) -> dict[int, list[int]]:
    """Tokenize `passage_text` once with `chat` and slice/tile to exact `prompt_lengths`."""
    base_ids = [int(t) for t in chat.encode(passage_text)]
    if not base_ids:
        raise ValueError("tokenized passage is empty")
    return {int(length): (base_ids * (length // len(base_ids) + 1))[:length] for length in prompt_lengths}


def _model_cuda_devices(model: Model) -> list[int]:
    devices = {model.embedding.device, model.norm.device, *(layer.device for layer in model.layers)}
    return sorted(device.index for device in devices if device.type == "cuda")


@torch.inference_mode()
def measure_scratchference_headline(
    config: Config,
    model: Model,
    prompts_by_length: dict[int, list[int]],
    max_new_tokens: int,
    *,
    monitor_factory: Callable[..., GpuMemoryMonitor] = GpuMemoryMonitor,
) -> dict:
    """Measure scratchference greedy decode on `prompts_by_length` with warmup and per-GPU VRAM peaks."""
    bench_config = dataclasses.replace(config, eos_token_id=-1)
    greedy = Sampling(temperature=0)
    devices = _model_cuda_devices(model)
    on_gpu = bool(devices)

    # One tiny warmup outside timing avoids blaming prompt 0 for Triton JIT / cuBLAS setup,
    # and warms every global length bucket the timed prompts will visit.
    first_prompt = next(iter(prompts_by_length.values()))
    generate(bench_config, model, first_prompt[: min(8, len(first_prompt))], 2, greedy)
    if on_gpu and (decoder := getattr(model, "_decode_graph", None)) is not None:
        from scratchference.cuda_graph import bucket_length

        needed_buckets = {
            bucket_length(len(p) + step, bench_config.max_context_length)
            for p in prompts_by_length.values()
            for step in range(1, max_new_tokens)
        }
        decoder.warm_buckets(needed_buckets)

    entries: list[dict] = []
    with monitor_factory(enabled=on_gpu) as monitor:
        for prompt_len, prompt_ids in prompts_by_length.items():
            if on_gpu:
                torch.cuda.empty_cache()
                for dev in devices:
                    torch.cuda.reset_peak_memory_stats(dev)
                monitor.reset_peaks()
            result = generate(bench_config, model, prompt_ids, max_new_tokens, greedy)
            decoded = len(result.token_ids) - 1
            gpu_memory = None
            if on_gpu:
                vram_by_gpu = {g["gpu"]: g for g in (monitor.peak_list() or [])}
                gpu_memory = []
                for dev in devices:
                    item: dict[str, float | int] = {
                        "gpu": dev,
                        "allocated_peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
                        "reserved_peak_gib": round(torch.cuda.max_memory_reserved(dev) / 2**30, 3),
                    }
                    if dev in vram_by_gpu:
                        item["vram_mib"] = vram_by_gpu[dev]["vram_mib"]
                        item["vram_gib"] = vram_by_gpu[dev]["vram_gib"]
                    gpu_memory.append(item)
            entries.append(
                {
                    "prompt_tokens": len(prompt_ids),
                    "new_tokens": len(result.token_ids),
                    "prefill_seconds": round(result.prefill_seconds, 4),
                    "decode_seconds": round(result.decode_seconds, 4),
                    "prefill_tokens_per_second": len(prompt_ids) / result.prefill_seconds,
                    "decode_tokens_per_second": (decoded / result.decode_seconds) if decoded else None,
                    "gpu_memory": gpu_memory,
                    "token_ids": result.token_ids,
                }
            )
    dtype_label = "FP16" if model.layers[0].compute_dtype == torch.float16 else str(model.layers[0].compute_dtype)
    return {
        "label": f"scratchference ({dtype_label})",
        "prompts": entries,
        **summarize_engine_prompts(entries),
    }


def _download_verified_tarball(url: str, dest: Path, expected_sha256: str) -> None:
    if dest.exists():
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest == expected_sha256:
            return
        dest.unlink()
    hasher = hashlib.sha256()
    tmp = dest.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "scratchference-gpu-run"})
    with urllib.request.urlopen(request, timeout=300) as resp, tmp.open("wb") as fh:
        while chunk := resp.read(1 << 20):
            hasher.update(chunk)
            fh.write(chunk)
    actual = hasher.hexdigest()
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}")
    tmp.replace(dest)


def ensure_llamacpp_binaries(work_dir: Path, *, on_gpu: bool) -> tuple[Path, Path, dict[str, str]]:
    """Download & verify pinned `b12887` binaries, returning `(llama_bench, llama_server, env)`."""
    bin_dir = work_dir / "bin"
    tar_dir = work_dir / "tarballs"
    bin_dir.mkdir(parents=True, exist_ok=True)
    tar_dir.mkdir(parents=True, exist_ok=True)

    assets = LLAMACPP_CUDA_ASSETS if on_gpu else LLAMACPP_CPU_ASSETS
    for name, url, sha in assets:
        marker = bin_dir / f".unpacked-{name}"
        if not marker.exists():
            archive = tar_dir / name
            _download_verified_tarball(url, archive, sha)
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(bin_dir, filter="data")
            marker.write_text(sha)

    bench_bin = next((p for p in bin_dir.rglob("llama-bench") if p.is_file()), None)
    server_bin = next((p for p in bin_dir.rglob("llama-server") if p.is_file()), None)
    if bench_bin is None or server_bin is None:
        raise FileNotFoundError(f"missing llama-bench or llama-server under {bin_dir}")

    lib_dirs = sorted({str(p.parent) for p in bin_dir.rglob("*.so*")})
    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([*lib_dirs, *([existing_ld] if existing_ld else [])])
    return bench_bin, server_bin, env


def download_gguf(gguf_dir: Path, filename: str) -> Path:
    """Download a pinned GGUF from `ggml-org/Inkling-2-Mini-GGUF` and verify its byte size."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

    gguf_dir.mkdir(parents=True, exist_ok=True)
    expected = get_hf_file_metadata(hf_hub_url(GGUF_REPO, filename, revision=GGUF_REVISION), token=False).size
    path = Path(hf_hub_download(GGUF_REPO, filename, revision=GGUF_REVISION, local_dir=gguf_dir, token=False))
    if path.stat().st_size != expected:
        raise RuntimeError(f"{filename} downloaded as {path.stat().st_size} bytes instead of {expected}")
    return path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _HttpError(RuntimeError):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _http_json(url: str, payload: dict | None = None, timeout: float = 600.0) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise _HttpError(int(err.code), f"HTTP {err.code} from {url}: {body[:500]}") from err


class SubprocessLlamacppRunner:
    """Runs real `llama-bench` and `llama-server` subprocesses for `b12887`."""

    def __init__(self, bench_bin: Path, server_bin: Path, env: dict[str, str], log_dir: Path):
        self.bench_bin = bench_bin
        self.server_bin = server_bin
        self.env = env
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def run_bench(
        self, model_path: Path, *, prompt_len: int, gen_len: int, reps: int, on_gpu: bool
    ) -> tuple[dict, list[dict] | None]:
        args = llama_bench_args(
            self.bench_bin, model_path, prompt_len=prompt_len, gen_len=gen_len, reps=reps, on_gpu=on_gpu
        )
        with GpuMemoryMonitor(enabled=on_gpu) as monitor:
            proc = subprocess.run(args, env=self.env, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(f"llama-bench failed ({proc.returncode}):\n{proc.stderr[-1500:]}")
            gpu_mem = monitor.peak_list()
        return parse_llama_bench_output(proc.stdout), gpu_mem

    def run_completions(
        self,
        model_path: Path,
        prompts_by_length: dict[int, list[int]],
        *,
        max_new_tokens: int,
        ctx_size: int,
        on_gpu: bool,
    ) -> list[dict]:
        port = _free_port()
        args = llama_server_args(self.server_bin, model_path, ctx_size=ctx_size, port=port, on_gpu=on_gpu)
        log_path = self.log_dir / f"llama-server-{model_path.stem}.log"
        base_url = f"http://127.0.0.1:{port}"
        entries: list[dict] = []

        with log_path.open("w", encoding="utf-8") as log_file, GpuMemoryMonitor(enabled=on_gpu) as monitor:
            proc = subprocess.Popen(args, env=self.env, stdout=log_file, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 300.0
                while True:
                    if proc.poll() is not None:
                        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                        raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
                    try:
                        status, body = _http_json(f"{base_url}/health", timeout=2.0)
                        if status == 200 and body.get("status") == "ok":
                            break
                    except _HttpError as err:
                        if err.code != 503:
                            raise
                    except (urllib.error.URLError, OSError, ValueError):
                        pass
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"llama-server did not become ready within 300s ({log_path})")
                    time.sleep(0.25)

                # Brief completion warmup so CUDA workspaces are initialized before timed prompts.
                first_prompt = next(iter(prompts_by_length.values()))
                _http_json(
                    f"{base_url}/completion",
                    llama_completion_payload(first_prompt[: min(4, len(first_prompt))], 2),
                    timeout=120.0,
                )

                for prompt_len, prompt_ids in prompts_by_length.items():
                    if on_gpu:
                        monitor.reset_peaks()
                    _, resp = _http_json(
                        f"{base_url}/completion",
                        llama_completion_payload(prompt_ids, max_new_tokens),
                        timeout=600.0,
                    )
                    parsed = parse_llama_completion_response(
                        resp, expected_prompt_tokens=len(prompt_ids), expected_new_tokens=max_new_tokens
                    )
                    parsed["gpu_memory"] = monitor.peak_list() if on_gpu else None
                    entries.append(parsed)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        return entries


def run_llamacpp_headline(
    prompts_by_length: dict[int, list[int]],
    *,
    max_new_tokens: int,
    on_gpu: bool,
    bench_prompt_len: int = 128,
    bench_gen_len: int = 32,
    bench_reps: int = 3,
    runner=None,
    gguf_resolver: Callable[[str], Path] | None = None,
    cleanup_gguf: bool = False,
    record: Callable[[dict[str, dict]], None] = lambda engines: None,
) -> dict[str, dict]:
    """Run `llama-bench` and `/completion` for pinned NVFP4 and IQ4_NL GGUFs on `prompts_by_length`."""
    if runner is None or gguf_resolver is None:
        raise ValueError("runner and gguf_resolver must be provided")
    needed = max(prompts_by_length) + max_new_tokens
    ctx_size = max(256, 1 << max(needed - 1, 0).bit_length())
    labels = {"llamacpp_nvfp4": "llama.cpp (NVFP4)", "llamacpp_iq4_nl": "llama.cpp (IQ4_NL)"}

    results: dict[str, dict] = {}
    for key, filename in GGUF_MODELS:
        model_path = gguf_resolver(filename)
        try:
            bench_res, bench_mem = runner.run_bench(
                model_path, prompt_len=bench_prompt_len, gen_len=bench_gen_len, reps=bench_reps, on_gpu=on_gpu
            )
            prompt_entries = runner.run_completions(
                model_path, prompts_by_length, max_new_tokens=max_new_tokens, ctx_size=ctx_size, on_gpu=on_gpu
            )
            results[key] = {
                "label": labels[key],
                "gguf": filename,
                "prompts": prompt_entries,
                "bench": {**bench_res, "gpu_memory": bench_mem},
                **summarize_engine_prompts(prompt_entries),
            }
            record(dict(results))
        finally:
            if cleanup_gguf and model_path.exists():
                shutil.rmtree(model_path, ignore_errors=True) if model_path.is_dir() else model_path.unlink(missing_ok=True)
    return results


def run_scratchference_subprocess(
    checkpoint: Path,
    prompts_by_length: dict[int, list[int]],
    max_new_tokens: int,
    work_dir: Path,
    *,
    placement: Placement = Placement(),
) -> dict:
    """Run `measure_scratchference_headline` in a fresh subprocess so CUDA contexts/graphs free on exit."""
    work_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = work_dir / "headline_prompts.json"
    out_path = work_dir / "scratchference_headline.json"
    prompts_path.write_text(json.dumps({str(k): v for k, v in prompts_by_length.items()}), encoding="utf-8")
    compute_dtype = str(placement.compute_dtype).removeprefix("torch.")
    cmd = [
        sys.executable, "-m", "gpu_run.headline", "--run-scratchference",
        "--checkpoint", str(checkpoint),
        "--prompts-json", str(prompts_path), "--max-new-tokens", str(max_new_tokens),
        "--out", str(out_path),
        "--first-device", placement.first_device,
        "--second-device", placement.second_device,
        "--split", str(placement.split),
        "--compute-dtype", compute_dtype,
    ]
    subprocess.run(cmd, check=True)
    return json.loads(out_path.read_text(encoding="utf-8"))


def _cli_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scratchference headline helper")
    parser.add_argument("--run-scratchference", action="store_true", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts-json", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-device", default="cpu")
    parser.add_argument("--second-device", default="cpu")
    parser.add_argument("--split", type=int, default=13)
    parser.add_argument("--compute-dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    args = parser.parse_args(argv)

    config = Config()
    placement = Placement(
        args.first_device,
        args.second_device,
        split=args.split,
        compute_dtype=getattr(torch, args.compute_dtype),
    )
    model = load_model(args.checkpoint, config, placement)
    raw_prompts = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    prompts = {int(k): [int(t) for t in v] for k, v in raw_prompts.items()}
    measured = measure_scratchference_headline(config, model, prompts, args.max_new_tokens)
    args.out.write_text(json.dumps(measured, indent=2), encoding="utf-8")


def measure_code_size(src_dir: Path) -> dict:
    """Count lines across `src/scratchference/*.py` matching `wc -l`."""
    files = {path.name: path.read_bytes().count(b"\n") for path in sorted(src_dir.glob("*.py"))}
    return {"total_lines": sum(files.values()), "files": files}


def summarize_engine_prompts(prompts: Sequence[dict]) -> dict:
    """Aggregate pooled prefill/decode tokens/s and per-GPU peak memory across prompt runs."""
    total_prompt = sum(int(entry["prompt_tokens"]) for entry in prompts)
    total_decoded = sum(max(int(entry["new_tokens"]) - 1, 0) for entry in prompts)
    total_prefill_s = sum(float(entry["prefill_seconds"]) for entry in prompts)
    total_decode_s = sum(float(entry["decode_seconds"]) for entry in prompts)

    peaks_by_gpu: dict[int, dict[str, float | int]] = {}
    for entry in prompts:
        for idx, gpu in enumerate(entry.get("gpu_memory") or []):
            gpu_idx = int(gpu.get("gpu", idx))
            cur = peaks_by_gpu.setdefault(gpu_idx, {"gpu": gpu_idx})
            for key in ("vram_mib", "vram_gib", "allocated_peak_gib", "reserved_peak_gib"):
                if key in gpu and gpu[key] is not None:
                    prev = cur.get(key)
                    val = int(gpu[key]) if key == "vram_mib" else float(gpu[key])
                    cur[key] = val if prev is None else max(prev, val)

    return {
        "prefill_tokens_per_second": (total_prompt / total_prefill_s) if total_prefill_s > 0 else None,
        "decode_tokens_per_second": (total_decoded / total_decode_s) if (total_decoded > 0 and total_decode_s > 0) else None,
        "peak_gpu_memory": [peaks_by_gpu[i] for i in sorted(peaks_by_gpu)] if peaks_by_gpu else None,
    }


def _token_agreement(reference_ids: Sequence[int], candidate_ids: Sequence[int]) -> dict:
    total = min(len(reference_ids), len(candidate_ids))
    first_diff = next((i for i in range(total) if reference_ids[i] != candidate_ids[i]), None)
    matches = sum(1 for i in range(total) if reference_ids[i] == candidate_ids[i])
    return {
        "compared_tokens": total,
        "exact_prefix_tokens": total if first_diff is None else first_diff,
        "first_diff_index": first_diff,
        "match_rate": (matches / total) if total > 0 else None,
    }


def build_headline_data(
    engines: dict[str, dict],
    prompt_ids_by_length: dict[int, list[int]],
    code_size: dict,
    *,
    sample_pending: bool = False,
) -> dict:
    """Compute aggregates, Spec #33 goal verdict, best single-prompt result, and token agreement."""
    normalized: dict[str, dict] = {}
    for key, engine in engines.items():
        agg = summarize_engine_prompts(engine.get("prompts", []))
        normalized[key] = {**engine, **agg}

    sf = normalized.get("scratchference_fp16", {})
    nvfp4 = normalized.get("llamacpp_nvfp4", {})
    iq4 = normalized.get("llamacpp_iq4_nl", {})

    sf_decode = sf.get("decode_tokens_per_second")
    nv_decode = nvfp4.get("decode_tokens_per_second")
    iq_decode = iq4.get("decode_tokens_per_second")
    nv_tg32 = (nvfp4.get("bench") or {}).get("tg", {}).get("tokens_per_second")
    iq_tg32 = (iq4.get("bench") or {}).get("tg", {}).get("tokens_per_second")

    goal_vs_prompt = (sf_decode >= nv_decode) if (sf_decode is not None and nv_decode is not None) else None
    goal_vs_bench = (sf_decode >= nv_tg32) if (sf_decode is not None and nv_tg32 is not None) else None
    # #33 names tg32. Pooled-vs-pooled stays in the summary as a milestone, but never decides the verdict.
    goal_met = goal_vs_bench
    goal_status = (
        None if goal_met is None else "met" if goal_met else "partial" if goal_vs_prompt else "not met"
    )

    sf_prompts = [p for p in sf.get("prompts", []) if p.get("decode_tokens_per_second") is not None]
    best_prompt_entry = max(sf_prompts, key=lambda p: p["decode_tokens_per_second"], default=None)
    best_single_prompt = None
    if best_prompt_entry is not None:
        p_len = int(best_prompt_entry["prompt_tokens"])
        nv_match = next((p for p in nvfp4.get("prompts", []) if p["prompt_tokens"] == p_len), None)
        iq_match = next((p for p in iq4.get("prompts", []) if p["prompt_tokens"] == p_len), None)
        nv_p_tps = nv_match.get("decode_tokens_per_second") if nv_match else None
        sf_p_tps = best_prompt_entry["decode_tokens_per_second"]
        best_single_prompt = {
            "prompt_tokens": p_len,
            "scratchference_decode_tps": sf_p_tps,
            "llamacpp_nvfp4_decode_tps": nv_p_tps,
            "llamacpp_iq4_nl_decode_tps": iq_match.get("decode_tokens_per_second") if iq_match else None,
            "ratio_vs_nvfp4_prompt": (sf_p_tps / nv_p_tps) if nv_p_tps else None,
            "beat_nvfp4_on_prompt": (sf_p_tps >= nv_p_tps) if nv_p_tps is not None else None,
        }

    agreement: dict[str, dict[str, dict]] = {}
    sf_by_len = {int(p["prompt_tokens"]): p.get("token_ids", []) for p in sf.get("prompts", [])}
    for key in ("llamacpp_nvfp4", "llamacpp_iq4_nl"):
        if key not in normalized:
            continue
        agreement[key] = {}
        for p in normalized[key].get("prompts", []):
            p_len = int(p["prompt_tokens"])
            if p_len in sf_by_len:
                agreement[key][str(p_len)] = _token_agreement(sf_by_len[p_len], p.get("token_ids", []))

    return {
        "name": "headline",
        "sample_pending": sample_pending,
        "same_session": True,
        "llama_cpp": {
            "release": LLAMACPP_RELEASE,
            "commit": LLAMACPP_COMMIT[:7],
            "commit_full": LLAMACPP_COMMIT,
            "gguf_repo": GGUF_REPO,
            "gguf_revision": GGUF_REVISION[:7],
            "gguf_revision_full": GGUF_REVISION,
            "flags": "-ngl 99 -sm layer -ts 1,3",
            "bench_flags": "-p 128 -n 32 -ngl 99 -sm layer -ts 1/3",
        },
        "prompts": {str(k): {"tokens": len(v), "no_extra_bos": True} for k, v in sorted(prompt_ids_by_length.items())},
        "engines": normalized,
        "token_agreement_vs_scratchference": agreement,
        "code_size": code_size,
        "summary": {
            "scratchference_decode_tps": sf_decode,
            "llamacpp_nvfp4_decode_tps": nv_decode,
            "llamacpp_iq4_nl_decode_tps": iq_decode,
            "llamacpp_nvfp4_bench_tg_tps": nv_tg32,
            "llamacpp_iq4_nl_bench_tg_tps": iq_tg32,
            "ratio_vs_nvfp4_prompt": (sf_decode / nv_decode) if (sf_decode is not None and nv_decode) else None,
            "ratio_vs_nvfp4_bench": (sf_decode / nv_tg32) if (sf_decode is not None and nv_tg32) else None,
            "goal_met_vs_nvfp4_prompt": goal_vs_prompt,
            "goal_met_vs_nvfp4_bench": goal_vs_bench,
            "goal_met": goal_met,
            "goal_status": goal_status,
            "floor_10_tps_met": (sf_decode >= FLOOR_DECODE_TPS) if sf_decode is not None else None,
            "best_single_prompt": best_single_prompt,
            "code_size_lines": code_size["total_lines"],
        },
    }


def _fmt_num(val: float | None, fmt: str = ".1f", suffix: str = "") -> str:
    return "—" if val is None else f"{val:{fmt}}{suffix}"


def _fmt_mem(gpus: list[dict] | None) -> str:
    if not gpus:
        return "—"
    parts = []
    for gpu in gpus:
        if "vram_mib" in gpu:
            gib = gpu.get("vram_gib", gpu["vram_mib"] / 1024)
            parts.append(f"GPU{gpu['gpu']}: {gpu['vram_mib']:,} MiB ({gib:.2f} GiB)")
        elif "allocated_peak_gib" in gpu:
            parts.append(f"GPU{gpu['gpu']}: {gpu['allocated_peak_gib']:.2f} / {gpu['reserved_peak_gib']:.2f} GiB")
    return " · ".join(parts) if parts else "—"


def _svg_grouped_bars(
    groups: list[tuple[str, list[tuple[str, float, str]]]],
    unit: str,
    width: int = 760,
    decimals: int = 1,
) -> str:
    """Render horizontal grouped bars with direct numeric labels as inline SVG."""
    max_val = max((val for _, bars in groups for _, val, _ in bars if val is not None), default=1.0)
    max_val = max(max_val, 1.0)
    label_x, bar_x, bar_w = 155, 165, 350
    y = 14
    elements: list[str] = []
    for group_label, bars in groups:
        elements.append(
            f'<text x="{label_x}" y="{y + 13}" text-anchor="end" font-size="12" font-weight="600" '
            f'fill="currentColor">{html.escape(group_label)}</text>'
        )
        for name, val, color in bars:
            w = max(2.0, (val / max_val) * bar_w) if val > 0 else 2.0
            val_str = f"{val:,.{decimals}f}"
            elements.append(
                f'<rect x="{bar_x}" y="{y + 2}" width="{w:.1f}" height="13" rx="3" fill="{color}"/>'
                f'<text x="{bar_x + w + 6:.1f}" y="{y + 13}" font-size="11" fill="currentColor">'
                f"{val_str} {html.escape(unit)} ({html.escape(name)})</text>"
            )
            y += 18
        y += 10
    height = max(60, y + 4)
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        'xmlns="http://www.w3.org/2000/svg">' + "".join(elements) + "</svg>"
    )


def render_headline_html(report: dict) -> str:
    """Render a self-contained HTML page (headline numbers first, charts and tables, no prose)."""
    hl = report["headline"]
    summary = hl["summary"]
    engines = hl["engines"]
    pending = bool(hl.get("sample_pending"))
    sf_color, nv_color, iq_color = "#2563eb", "#10b981", "#f59e0b"

    sf_tps = summary.get("scratchference_decode_tps")
    nv_tps = summary.get("llamacpp_nvfp4_decode_tps")
    iq_tps = summary.get("llamacpp_iq4_nl_decode_tps")
    nv_tg = summary.get("llamacpp_nvfp4_bench_tg_tps")
    ratio_p = summary.get("ratio_vs_nvfp4_prompt")
    ratio_b = summary.get("ratio_vs_nvfp4_bench")

    if pending:
        verdict_label = "PENDING (SAMPLE)"
        verdict_cls = "badge pending"
    elif summary.get("goal_met"):
        verdict_label = "GOAL MET"
        verdict_cls = "badge pass"
    elif summary.get("goal_status") == "partial":
        verdict_label = "PARTIAL (pooled milestone met, tg32 not)"
        verdict_cls = "badge pending"
    else:
        verdict_label = "NOT MET"
        verdict_cls = "badge fail"

    best = summary.get("best_single_prompt") or {}
    best_tok = best.get("prompt_tokens")
    best_str = (
        f"{best['scratchference_decode_tps']:.1f} tok/s @ {best_tok:,} tok"
        if best.get("scratchference_decode_tps") is not None and best_tok is not None
        else "—"
    )
    best_sub = (
        f"vs llama.cpp NVFP4 {_fmt_num(best.get('llamacpp_nvfp4_decode_tps'))} · "
        f"IQ4_NL {_fmt_num(best.get('llamacpp_iq4_nl_decode_tps'))} "
        f"({_fmt_num(best.get('ratio_vs_nvfp4_prompt'), '.2f', '×')} NVFP4)"
    )

    code_size = hl["code_size"]
    total_lines = code_size["total_lines"]
    file_count = len(code_size.get("files", {}))

    # Grouped decode & prefill charts (prompts, pooled decode, and llama-bench).
    prompt_lens = sorted({int(p["prompt_tokens"]) for e in engines.values() for p in e.get("prompts", [])})
    engine_defs = [
        ("scratchference_fp16", "scratchference FP16", sf_color),
        ("llamacpp_nvfp4", "llama.cpp NVFP4", nv_color),
        ("llamacpp_iq4_nl", "llama.cpp IQ4_NL", iq_color),
    ]

    def _prompt_bars(metric_key: str, prefix: str) -> list[tuple[str, list[tuple[str, float, str]]]]:
        groups = []
        for p_len in prompt_lens:
            bars = []
            for e_key, e_name, color in engine_defs:
                entry = next((p for p in engines.get(e_key, {}).get("prompts", []) if p["prompt_tokens"] == p_len), None)
                if entry and entry.get(metric_key) is not None:
                    bars.append((e_name, float(entry[metric_key]), color))
            if bars:
                groups.append((f"{prefix} ({p_len:,} tok)", bars))
        return groups

    decode_groups = _prompt_bars("decode_tokens_per_second", "Decode")
    prefill_groups = _prompt_bars("prefill_tokens_per_second", "Prefill")
    for label, bars in (
        (
            "Decode (pooled)",
            [
                (e_name, float(engines[e_key]["decode_tokens_per_second"]), color)
                for e_key, e_name, color in engine_defs
                if engines.get(e_key, {}).get("decode_tokens_per_second") is not None
            ],
        ),
        (
            "llama-bench tg32",
            [
                (e_name, float(engines[e_key]["bench"]["tg"]["tokens_per_second"]), color)
                for e_key, e_name, color in engine_defs
                if (engines.get(e_key, {}).get("bench") or {}).get("tg")
            ],
        ),
    ):
        if bars:
            decode_groups.append((label, bars))
    bench_pp_bars = [
        (e_name, float(engines[e_key]["bench"]["pp"]["tokens_per_second"]), color)
        for e_key, e_name, color in engine_defs
        if (engines.get(e_key, {}).get("bench") or {}).get("pp")
    ]
    if bench_pp_bars:
        prefill_groups.append(("llama-bench pp128", bench_pp_bars))

    decode_svg = _svg_grouped_bars(decode_groups, "tok/s")
    prefill_svg = _svg_grouped_bars(prefill_groups, "tok/s")

    # Peak GPU memory SVG (GPU 0 & GPU 1 MiB).
    mem_groups: list[tuple[str, list[tuple[str, float, str]]]] = []
    for e_key, e_name, color in engine_defs:
        peak = engines.get(e_key, {}).get("peak_gpu_memory") or []
        bars = [(f"GPU {g['gpu']}", float(g["vram_mib"]), color) for g in peak if "vram_mib" in g]
        if bars:
            mem_groups.append((e_name, bars))
    mem_svg = _svg_grouped_bars(mem_groups, "MiB", decimals=0) if mem_groups else "<p class='note'>CPU run — no GPU VRAM.</p>"

    # Prompt benchmark table rows.
    agree = hl.get("token_agreement_vs_scratchference", {})
    prompt_rows_html = ""
    for e_key, e_name, _ in engine_defs:
        engine = engines.get(e_key)
        if not engine:
            continue
        for p in engine.get("prompts", []):
            p_len = int(p["prompt_tokens"])
            ag = (agree.get(e_key) or {}).get(str(p_len))
            ag_str = "baseline" if e_key == "scratchference_fp16" else (
                "—" if not ag or ag["match_rate"] is None else (
                    f"{ag['match_rate']:.0%} (1st diff @{ag['first_diff_index']})"
                    if ag["first_diff_index"] is not None
                    else "100% exact"
                )
            )
            prompt_rows_html += (
                "<tr>"
                f"<td>{html.escape(e_name)}</td>"
                f"<td>{p_len:,}</td>"
                f"<td>{int(p['new_tokens']):,}</td>"
                f"<td>{_fmt_num(p.get('prefill_tokens_per_second'))}</td>"
                f"<td>{_fmt_num(p.get('decode_tokens_per_second'), '.2f')}</td>"
                f"<td>{float(p['prefill_seconds']):.2f} s</td>"
                f"<td>{float(p['decode_seconds']):.2f} s</td>"
                f"<td>{html.escape(_fmt_mem(p.get('gpu_memory')))}</td>"
                f"<td>{html.escape(ag_str)}</td>"
                "</tr>"
            )

    bench_rows_html = ""
    for e_key, e_name, _ in engine_defs:
        bench = (engines.get(e_key) or {}).get("bench")
        if not bench:
            continue
        pp = bench["pp"]
        tg = bench["tg"]
        bench_rows_html += (
            "<tr>"
            f"<td>{html.escape(e_name)}</td>"
            f"<td>{pp['tokens_per_second']:.1f} ± {pp.get('stddev_ts', 0.0):.1f}</td>"
            f"<td>{tg['tokens_per_second']:.2f} ± {tg.get('stddev_ts', 0.0):.2f}</td>"
            f"<td>{html.escape(_fmt_mem(bench.get('gpu_memory')))}</td>"
            "</tr>"
        )

    code_rows_html = "".join(
        f"<tr><td><code>{html.escape(name)}</code></td><td>{lines:,}</td></tr>"
        for name, lines in code_size.get("files", {}).items()
    )
    code_rows_html += f"<tr class='total'><td><b>Total (<code>src/scratchference/*.py</code>)</b></td><td><b>{total_lines:,}</b></td></tr>"

    env = report.get("environment", {})
    gpus_label = ", ".join(env.get("gpus") or [report.get("device", "cpu")])
    lcpp = hl["llama_cpp"]
    ckpt = report.get("checkpoint", {})
    pending_banner = (
        '<div class="banner"><b>SAMPLE / PENDING DATA:</b> Layout preview rendered from sample/pending numbers only. '
        "Populate real same-session 2×T4 measurements with <code>uv run python -m gpu_run --study headline</code>.</div>"
        if pending
        else ""
    )
    title_suffix = " [SAMPLE / PENDING]" if pending else ""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>scratchference vs llama.cpp — 2×T4 Decode Headline (#39){title_suffix}</title>
<style>
  :root {{
    --bg:#f8fafc; --card:#ffffff; --border:#e2e8f0; --fg:#0f172a; --muted:#475569;
    --pass-bg:#dcfce7; --pass-fg:#166534; --fail-bg:#fee2e2; --fail-fg:#991b1b;
    --pend-bg:#fef3c7; --pend-fg:#92400e;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg:#0b1120; --card:#111827; --border:#1f2937; --fg:#f1f5f9; --muted:#94a3b8;
      --pass-bg:#052e16; --pass-fg:#86efac; --fail-bg:#450a0a; --fail-fg:#fca5a5;
      --pend-bg:#451a03; --pend-fg:#fde68a;
    }}
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:14px/1.5 system-ui,-apple-system,sans-serif; }}
  .wrap {{ max-width:1040px; margin:0 auto; display:grid; gap:18px; }}
  h1 {{ font-size:20px; margin:0; }}
  h2 {{ font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 12px; }}
  .sub {{ color:var(--muted); margin:4px 0 0; font-size:13px; }}
  .banner {{ background:var(--pend-bg); color:var(--pend-fg); border:1px solid var(--border); border-radius:8px; padding:12px 16px; font-size:13px; }}
  .tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }}
  .tile,.card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:16px; }}
  .tile b {{ font-size:22px; display:block; margin-bottom:4px; font-variant-numeric:tabular-nums; }}
  .tile span,.note {{ font-size:12px; color:var(--muted); margin:8px 0 0; }}
  .badge {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px; font-weight:700; }}
  .pass {{ background:var(--pass-bg); color:var(--pass-fg); }}
  .fail {{ background:var(--fail-bg); color:var(--fail-fg); }}
  .pending {{ background:var(--pend-bg); color:var(--pend-fg); }}
  .legend {{ display:flex; gap:16px; flex-wrap:wrap; font-size:12px; color:var(--muted); margin-bottom:10px; }}
  .sw {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }}
  table {{ border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }}
  th,td {{ text-align:right; padding:7px 8px; border-bottom:1px solid var(--border); }}
  th:first-child,td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; }}
  tr.total td {{ border-top:2px solid var(--border); border-bottom:none; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:18px; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div>
    <h1>scratchference FP16 vs llama.cpp (NVFP4 / IQ4_NL) — Same-Session 2×T4 Headline (#39)</h1>
    <p class="sub">Run <code>{html.escape(str(report.get('run_id', '—')))}</code> · Commit <code>{html.escape(str(report.get('commit', '—'))[:7])}</code> · {html.escape(gpus_label)} · Same token ids (no extra BOS)</p>
  </div>
  {pending_banner}

  <div class="tiles">
    <div class="tile">
      <b><span class="{verdict_cls}">{verdict_label}</span></b>
      <span>Spec #33 goal (pooled ≥ NVFP4 <code>tg32</code>): {_fmt_num(sf_tps, '.2f')} vs {_fmt_num(nv_tg, '.2f')} tok/s ({_fmt_num(ratio_b, '.2f', '×')}) · milestone, pooled vs pooled: {_fmt_num(nv_tps, '.2f')} tok/s ({_fmt_num(ratio_p, '.2f', '×')})</span>
    </div>
    <div class="tile">
      <b>{html.escape(best_str)}</b>
      <span>Best single-prompt decode (scratchference FP16): {html.escape(best_sub)}</span>
    </div>
    <div class="tile">
      <b>{_fmt_num(sf_tps, '.2f')} / {_fmt_num(nv_tps, '.2f')} / {_fmt_num(iq_tps, '.2f')}</b>
      <span>Pooled decode tok/s: scratchference FP16 / llama.cpp NVFP4 / IQ4_NL</span>
    </div>
    <div class="tile">
      <b>{total_lines:,} lines</b>
      <span>Code size (<code>wc -l src/scratchference/*.py</code> across {file_count} files; {PRE_SPEC_CODE_LINES:,} pre-Spec #33)</span>
    </div>
  </div>

  <div class="card">
    <h2>Decode Throughput (tokens/s — higher is better)</h2>
    <div class="legend">
      <span><i class="sw" style="background:{sf_color}"></i>scratchference FP16</span>
      <span><i class="sw" style="background:{nv_color}"></i>llama.cpp NVFP4</span>
      <span><i class="sw" style="background:{iq_color}"></i>llama.cpp IQ4_NL</span>
    </div>
    {decode_svg}
  </div>

  <div class="card">
    <h2>Prefill Throughput (tokens/s — higher is better)</h2>
    {prefill_svg}
  </div>

  <div class="card">
    <h2>Same-Session Prompt Decode (128 greedy tokens, identical token ids, no extra BOS)</h2>
    <table>
      <tr><th>Engine</th><th>Prompt</th><th>New</th><th>Prefill tok/s</th><th>Decode tok/s</th><th>Prefill s</th><th>Decode s</th><th>Peak VRAM</th><th>Greedy match vs scratchference</th></tr>
      {prompt_rows_html}
    </table>
    <p class="note">Decode tok/s = <code>(new_tokens - 1) / decode_seconds</code> for all engines. <code>llama.cpp</code> receives identical token ids via <code>/completion</code> with <code>tokens_evaluated == prompt_tokens</code>.</p>
  </div>

  <div class="grid2">
    <div class="card">
      <h2><code>llama-bench</code> Continuity (#15: <code>pp128</code> &amp; <code>tg32</code>)</h2>
      <table>
        <tr><th>GGUF</th><th>pp128 (tok/s)</th><th>tg32 (tok/s)</th><th>Peak VRAM</th></tr>
        {bench_rows_html}
      </table>
      <p class="note"><code>{html.escape(lcpp['bench_flags'])}</code></p>
    </div>
    <div class="card">
      <h2>Peak GPU Memory (<code>nvidia-smi</code>, MiB)</h2>
      {mem_svg}
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Scratchference Code Size (<code>src/scratchference/*.py</code>)</h2>
      <table>
        <tr><th>File</th><th>Lines</th></tr>
        {code_rows_html}
      </table>
    </div>
    <div class="card">
      <h2>Session Provenance &amp; Precision</h2>
      <table>
        <tr><th>Item</th><th>Pinned / Measured</th></tr>
        <tr><td>Official checkpoint</td><td><code>{html.escape(str(ckpt.get('repo', 'thinkingmachines/Inkling-2-Mini')))}</code> @ <code>{html.escape(str(ckpt.get('revision', 'c9d0283'))[:7])}</code></td></tr>
        <tr><td>llama.cpp release</td><td><code>{html.escape(lcpp['release'])}</code> (commit <code>{html.escape(lcpp['commit'])}</code>, CUDA 12.8 binaries)</td></tr>
        <tr><td>GGUF source</td><td><code>{html.escape(lcpp['gguf_repo'])}</code> @ <code>{html.escape(lcpp['gguf_revision'])}</code></td></tr>
        <tr><td>llama.cpp split flags</td><td><code>{html.escape(lcpp['flags'])}</code></td></tr>
        <tr><td>Environment</td><td>Python {html.escape(str(env.get('python', '—')))} · torch {html.escape(str(env.get('torch', '—')))} · triton {html.escape(str(env.get('triton', '—')))}</td></tr>
        <tr><td>sm_75 quantization note</td><td>scratchference computes FP16 (NVFP4 L0–19, MXFP8 L20–23); llama.cpp quantizes activations to Q8_1 (NVFP4 GGUF stores dense/L20–23 in Q8_0)</td></tr>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""


if __name__ == "__main__":
    _cli_main()

