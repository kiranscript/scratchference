# Scratchference

A from-scratch inference engine for one model, Inkling 2 Mini.

## Language

**Inkling 2 Mini**:
Thinking Machines' 26.4B looped MoE model (`thinkingmachines/Inkling-2-Mini`), the only model this project targets.
_Avoid_: Inkling mini (an unofficial broken test fixture), Inkling 2 Small (a different 594B model)

**Physical layer** / **Layer application**:
A physical layer is one of the 24 sets of decoder weights. A layer application is one execution of a physical layer; each token gets 48 of them.
_Avoid_: effective layer, virtual layer

**Loop** / **Pass**:
The loop is physical layers 6–17, which run several times with the same weights. A pass is one trip through the loop. Every pass after the first restarts from the prelude's output and receives messages from the previous pass, rather than continuing from where the previous pass ended.
_Avoid_: recurrence, iteration

**Prelude** / **Coda**:
The prelude is physical layers 0–5, which run once before the loop. The coda is physical layers 18–23, which run once after it.
_Avoid_: pre-loop layers, post-loop layers

**Local layer** / **Global layer**:
A local layer attends only within a sliding window of recent tokens. A global layer (physical layers 5, 11, 17 and 23) attends over the full context.
_Avoid_: sliding layer, hybrid layer, full layer

**Message**:
What a later pass receives from the previous pass, one for each of a loop layer's query, key, value and MLP inputs.
_Avoid_: cross-pass state

**Message gate**:
The learned weighting that mixes a message into a loop layer's input.
_Avoid_: controller

**Block**:
A group of 6 consecutive physical layers. The model's attention residuals read the states saved at block boundaries.
_Avoid_: stage, segment

**Reference**:
The transformers implementation of Inkling 2 Mini. When the engine disagrees with it, the engine is wrong.
_Avoid_: ground truth, oracle

**Tiny config**:
A shrunken random-weight model with Inkling 2 Mini's full architecture. Used to compare the engine and the reference in seconds on a CPU.
_Avoid_: toy model, mini model

**Parity**:
The engine and the reference produce matching outputs, such as logits or a layer's hidden states, for the same weights and inputs, within a stated tolerance.
_Avoid_: correctness, equivalence

**Layer parity**:
Parity for a single physical layer, on its output hidden states. It uses random weights on the tiny config and real checkpoint weights on a GPU, where it is the closest check to the full model that fits in memory.
_Avoid_: real-weight test, partial parity

**Transcript**:
The saved output for the fixed set of prompts. A person reads it to judge whether the real checkpoint is coherent.
_Avoid_: sample output, demo
