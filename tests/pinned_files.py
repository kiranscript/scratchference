"""The pinned checkpoint's small files that the tests read: the tokenizer, the chat template and the configs.

The revision is the one the expert-weight fixtures pin. The files are fetched once, anonymously, into a cache outside
the repo that every working copy shares, and checked against their SHA-256. CI keeps the cache between runs. To fill it
by hand:

    uv run python tests/pinned_files.py
"""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from expert_fixtures import MANIFEST

SHA256 = {
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "generation_config.json": "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
}
DIRECTORY = Path.home() / ".cache" / "scratchference" / MANIFEST["revision"]


def pinned_files() -> Path:
    """The directory holding the files, after fetching any that are missing or damaged."""
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        path = DIRECTORY / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            fetch(name, digest, path)
    return DIRECTORY


def fetch(name: str, digest: str, path: Path) -> None:
    url = f"https://huggingface.co/{MANIFEST['repo']}/resolve/{MANIFEST['revision']}/{name}"
    request = urllib.request.Request(url, headers={"User-Agent": "range-fetch"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"{url} doesn't hold the pinned bytes")
    # Renamed into place, so that a test running at the same time never reads half a file.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(data)
    os.replace(file.name, path)


if __name__ == "__main__":
    print(pinned_files())
