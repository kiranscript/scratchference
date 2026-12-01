"""What the tokens already seen leave behind for the ones after them.

Everything cached keeps the device and dtype it arrives with, so each layer application's entries live where its
physical layer runs.
"""

import torch
from torch import Tensor

from scratchference.config import Config


def check_limits(config: Config, cached: int, batch: int, new: int) -> None:
    """Fail if `batch` sequences are too many to run at once, or one with `cached` tokens can't take `new` more."""
    if batch > config.max_batch_size:
        raise ValueError(
            f"{batch} sequences exceed the batch size of {config.max_batch_size} (Config.max_batch_size)"
        )
    check_context_length(config, cached + new, f"{cached} cached and {new} new tokens")


def check_context_length(config: Config, length: int, tokens: str) -> None:
    """Fail if a sequence of `length` tokens is over the context cap. `tokens` describes them in the message."""
    if length > config.max_context_length:
        raise ValueError(
            f"{tokens} exceed the context cap of {config.max_context_length} (Config.max_context_length)"
        )


class Cache:
    """The KV cache of a batch of sequences: separate entries for every layer application, so every pass has its own."""

    def __init__(self, config: Config):
        self.config = config
        self._layer_applications: dict[tuple[int, int], LayerApplicationCache] = {}

    @property
    def length(self) -> int:
        """The number of tokens each sequence has run through the whole model."""
        first = self._layer_applications.get((0, 0))
        return 0 if first is None else first.length

    def layer_application(self, layer_index: int, pass_index: int) -> "LayerApplicationCache":
        """The entries of one layer application."""
        key = layer_index, pass_index
        if key not in self._layer_applications:
            window = None if layer_index in self.config.global_layers else self.config.sliding_window_size
            self._layer_applications[key] = LayerApplicationCache(self.config.max_context_length, window)
        return self._layer_applications[key]


class LayerApplicationCache:
    """One layer application's keys and values, and the last inputs of its four short convolutions.

    A global layer keeps every token's keys and values, in room set aside for the context cap. A local layer keeps
    only those the next token's window still reaches: the last `window - 1`.
    """

    def __init__(self, capacity: int, window: int | None):
        self.capacity = capacity
        self.window = window
        self.length = 0  # tokens seen, which for a local layer is more than it keeps
        self._keys_values: tuple[Tensor, Tensor] | None = None
        self._convolution_inputs: dict[str, Tensor] = {}

    def extend_keys_values(self, keys: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
        """Take new tokens' keys and values, [batch, kv heads, sequence, head dim].

        Returns those of every token the new ones may attend to, oldest first, ending with their own.
        """
        new = keys.shape[2]
        if self.window is None:
            if self._keys_values is None:
                self._keys_values = tuple(
                    x.new_empty(*x.shape[:2], self.capacity, x.shape[3]) for x in (keys, values)
                )
            for room, x in zip(self._keys_values, (keys, values)):
                room[:, :, self.length : self.length + new] = x
            self.length += new
            return tuple(room[:, :, : self.length] for room in self._keys_values)

        if self._keys_values is not None:
            keys, values = (torch.cat(pair, dim=2) for pair in zip(self._keys_values, (keys, values)))
        # Copies, so that the tokens the window has passed can be freed.
        self._keys_values = tuple(x[:, :, max(x.shape[2] - self.window + 1, 0) :].clone() for x in (keys, values))
        self.length += new
        return keys, values

    def extend_convolution(self, name: str, inputs: Tensor, taps: int) -> Tensor:
        """Take new tokens' inputs to a short convolution, [batch, sequence, channels].

        Returns them preceded by the `taps - 1` tokens before them, zeros at the start of a sequence.
        """
        past = self._convolution_inputs.get(name)
        if past is None:
            past = inputs.new_zeros(inputs.shape[0], taps - 1, inputs.shape[2])
        extended = torch.cat([past, inputs], dim=1)
        self._convolution_inputs[name] = extended[:, extended.shape[1] - (taps - 1) :].clone()
        return extended
