import pytest
import torch
from tiny import reference_model, save_checkpoint, save_stored_precision_checkpoint

# The tiny config's tensors are too small to gain from threads, and when other processes are busy, torch's threads
# spend their time waiting for one another: the tests then run several times slower.
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def reference():
    return reference_model()


@pytest.fixture(scope="session")
def checkpoint(reference, tmp_path_factory):
    return save_checkpoint(reference, tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="session")
def stored_precision_checkpoint(checkpoint, tmp_path_factory):
    return save_stored_precision_checkpoint(checkpoint, tmp_path_factory.mktemp("stored"))
