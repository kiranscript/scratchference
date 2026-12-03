"""What runs in the compute precision, what stays in FP32, and where the casts are.

The compute precision is one setting, `Placement.compute_dtype`: FP32 on the CPU, FP16 on a T4, BF16 on an L4 or A100.

In the compute precision:

- the large projections: query, key, value, relative-state, sink, attention-gate, output and unembedding projections
  (the unembedding accumulates in FP32 on CUDA, matching the reference), the dynamic short convolutions' tap
  projections and the message gates' low-rank down projections;
- the relative-position logits, and attention's two matmuls (queries with keys, probabilities with values);
- attention's logits, relative-position logits added, up to the softmax;
- the expert matmuls.

In FP32, as everything the reference keeps there: norms, the softmax with sinks, softcaps, router scoring, L2 clips and
log scaling, short convolutions, attention residuals and message attention, the message gates, the attention output
gate, residual adds, expert-output accumulation, and the logits.

Casts follow the reference. An input is cast to a weight's dtype for its matmul and the result is upcast to FP32. States
passed from one operation to the next are FP32 tensors, but where the reference casts one back to the compute precision,
its values are rounded to it. A state that only matmuls read after that is passed on in the compute precision. Rounded
are:

- the output of every norm that feeds attention or MoE, of the embedding's norm and of the final one;
- queries and relative states after their L2 clip;
- every short convolution's output;
- the experts' accumulated output;
- each layer application's output, after the last residual add.

The loader decides a weight's dtype, and the forward pass takes its casts from the weights. Weights named below and the
unembedding are converted to the compute precision (with a finite/range check on the unembedding at load) and the other
dense weights to FP32. The tensors the checkpoint stores in FP32 (the attention-residual and message queries and the
router biases) therefore stay in FP32. The embedding is kept as stored and upcast where it is used. Expert weights are
kept packed, and decoded to the compute precision.
"""

import torch
from torch import Tensor

# The weights of one physical layer that follow the compute precision, by the checkpoint's names without the layer's
# prefix. A layer has only some of them.
COMPUTE_PRECISION_WEIGHTS = frozenset(
    [
        "attn.wq_du.weight",
        "attn.wk_dv.weight",
        "attn.wv_dv.weight",
        "attn.wr_du.weight",
        "attn.attn_sink_proj.weight",
        "attn.gate_attn.weight",
        "attn.wo_ud.weight",
        "attn.rel_logits_proj.proj",
        "attn.k_sconv.weight_proj",
        "attn.v_sconv.weight_proj",
        *(f"controllers.{name}.down_weight" for name in ("attn", "k", "v", "mlp")),
    ]
)


def linear(x: Tensor, weight: Tensor) -> Tensor:
    """`x` times the transpose of `weight` [out, in], computed in the weight's dtype and returned in FP32."""
    return (x.to(weight.dtype) @ weight.T).float()


def rounded(x: Tensor, dtype: torch.dtype) -> Tensor:
    """`x` rounded to `dtype` and returned in FP32, for the places where the reference casts a state to the compute
    precision between two matmuls.
    """
    return x.to(dtype).float()
