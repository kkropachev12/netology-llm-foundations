"""Optional verified range downloads for slow or unstable Hub connections."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
from time import perf_counter, sleep

from huggingface_hub import HfApi, hf_hub_url
import requests


MIB = 1024 ** 2


def range_download(repo, filename, folder, workers=24, prefix=None):
    """Download official LFS bytes into one file, then verify its SHA-256.

    Range writes avoid creating a second full-sized copy during reconstruction.
    A previously downloaded contiguous prefix can be reused if provided.
    """
    start = perf_counter()
    metadata = next(file for file in HfApi().model_info(repo, files_metadata=True).siblings
                    if file.rfilename == filename)
    size = metadata.size
    expected = metadata.lfs.sha256
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if path.exists():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == expected:
                return path, perf_counter() - start
        path.unlink()

    url = hf_hub_url(repo, filename)
    with requests.get(url, allow_redirects=False, stream=True, timeout=30) as response:
        response.raise_for_status()
        direct_url = response.headers.get("Location", url)

    partial = path.with_suffix(path.suffix + ".part")
    if prefix is not None:
        Path(prefix).replace(partial)
    offset = partial.stat().st_size if prefix is not None else 0
    if offset > size:
        raise ValueError("Invalid download prefix")

    fd = os.open(partial, os.O_WRONLY | os.O_CREAT, 0o600)
    os.ftruncate(fd, size)

    def retrieve(bounds):
        left, right = bounds
        position = left
        for attempt in range(5):
            try:
                headers = {"Range": f"bytes={position}-{right - 1}"}
                # Refresh signed URL via the Hub if the initial URL stops working.
                source = direct_url if attempt == 0 else url
                with requests.get(source, headers=headers, stream=True, timeout=(20, 40)) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != (
                        f"bytes {position}-{right - 1}/{size}"
                    ):
                        raise ValueError("Unexpected HTTP range response")
                    for chunk in response.iter_content(256 * 1024):
                        written = os.pwrite(fd, chunk, position)
                        if written != len(chunk):
                            raise OSError("Incomplete range write")
                        position += written
                if position == right:
                    return right - left
            except (requests.RequestException, OSError, ValueError):
                if attempt == 4:
                    raise RuntimeError(f"Download failed for range {position}-{right}") from None
                sleep(1 + attempt)
        raise RuntimeError(f"Incomplete range {position}-{right}")

    try:
        block = 4 * MIB
        ranges = [(left, min(left + block, size)) for left in range(offset, size, block)]
        total, displayed = offset, offset
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(retrieve, bounds) for bounds in ranges]
            for future in as_completed(futures):
                total += future.result()
                if total - displayed >= 32 * MIB or total == size:
                    print(f"{filename}: {total / MIB:.0f}/{size / MIB:.0f} MiB; "
                          f"{(total-offset)/(perf_counter()-start)/MIB:.2f} MiB/s", flush=True)
                    displayed = total
        os.fsync(fd)
    finally:
        os.close(fd)
    with partial.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch for {filename}")
    partial.replace(path)
    return path, perf_counter() - start
