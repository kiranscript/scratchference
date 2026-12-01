import pytest

from scratchference.config import Config


# The engine reads the block states by position: the prelude's whole blocks first, then the loop's, starting with the
# loop's own input. So the loop has to start and end where blocks do, after a prelude.
@pytest.mark.parametrize(
    "overrides",
    [
        dict(loop_layer_index_start=0),
        dict(loop_layer_index_start=7),
        dict(loop_layer_index_end=17),
        dict(loop_layer_index_start=12, loop_layer_index_end=12),
        dict(loop_layer_index_end=30),
    ],
    ids=["no-prelude", "start-inside-a-block", "end-inside-a-block", "empty-loop", "ends-past-the-model"],
)
def test_config_rejects_loop_bounds(overrides):
    with pytest.raises(ValueError, match="loop"):
        Config(**overrides)


def test_config_rejects_fewer_than_one_pass():
    with pytest.raises(ValueError, match="loop_num_passes"):
        Config(loop_num_passes=0)


def test_v1_runs_one_sequence_by_default():
    assert Config().max_batch_size == 1
