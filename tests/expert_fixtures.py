"""The expert-weight fixtures: small slices of the real checkpoint, at the byte ranges pinned in the manifest.

`fixtures/experts/manifest.json` pins the checkpoint revision and, for every fixture tensor, its byte ranges
[start, end) in the checkpoint file, one per chosen expert. A range starts at
`8 + header_length + source_data_offsets[0]` plus the offset of the chosen expert's rows within the source tensor.

To fetch the fixtures again, anonymously and by those ranges only:

    uv run python tests/expert_fixtures.py OUTPUT_DIRECTORY
"""

import json
import sys
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import save_file

DIRECTORY = Path(__file__).parent / "fixtures" / "experts"
MANIFEST = json.loads((DIRECTORY / "manifest.json").read_text())
DTYPES = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}


def fetch_range(start: int, end: int) -> bytes:
    url = "https://huggingface.co/{repo}/resolve/{revision}/{file}".format_map(MANIFEST)
    headers = {"Range": f"bytes={start}-{end - 1}", "User-Agent": "range-fetch"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        # Check before reading: a server that ignored the range would send the whole 19.5 GB file.
        if response.status != 206:
            raise RuntimeError(f"expected a partial response, got status {response.status}")
        data = response.read()
    if len(data) != end - start:
        raise RuntimeError(f"expected {end - start} bytes, got {len(data)}")
    return data


def fetch_fixture(filename: str) -> dict[str, torch.Tensor]:
    """One fixture's tensors, read live from the checkpoint and keyed by the checkpoint's names."""
    tensors = {}
    for name, entry in MANIFEST["fixtures"][filename].items():
        data = bytearray(b"".join(fetch_range(*byte_range) for byte_range in entry["byte_ranges"]))
        flat = torch.frombuffer(data, dtype=torch.uint8).view(DTYPES[entry["dtype"]])
        tensors[name] = flat.reshape(entry["shape"]).clone()
    return tensors


if __name__ == "__main__":
    output = Path(sys.argv[1])
    for filename in MANIFEST["fixtures"]:
        save_file(fetch_fixture(filename), output / filename, metadata={"format": "pt"})
        print(output / filename)
