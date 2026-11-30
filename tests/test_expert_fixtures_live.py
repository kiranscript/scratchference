"""Optional: the committed fixtures are what the checkpoint holds at the pinned byte ranges. Needs the network."""

import os

import pytest
import torch
from expert_fixtures import DIRECTORY, MANIFEST, fetch_fixture
from safetensors.torch import load_file


@pytest.mark.skipif(os.environ.get("REFETCH_FIXTURES") != "1", reason="set REFETCH_FIXTURES=1 to fetch live")
@pytest.mark.parametrize("filename", MANIFEST["fixtures"])
def test_fixture_matches_the_pinned_byte_ranges(filename):
    committed = load_file(DIRECTORY / filename)

    live = fetch_fixture(filename)

    assert live.keys() == committed.keys()
    for name, tensor in live.items():
        assert (tensor.dtype, tensor.shape) == (committed[name].dtype, committed[name].shape), name
        # Bytes, so that nothing is rounded in the comparison.
        assert torch.equal(tensor.view(torch.uint8), committed[name].view(torch.uint8)), name
