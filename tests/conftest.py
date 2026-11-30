import pytest
from tiny import reference_model


@pytest.fixture(scope="session")
def reference():
    return reference_model()


@pytest.fixture(scope="session")
def checkpoint(reference, tmp_path_factory):
    """The reference's weights, saved under the original checkpoint's tensor names."""
    directory = tmp_path_factory.mktemp("tiny")
    reference.save_pretrained(directory)
    return directory / "model.safetensors"
