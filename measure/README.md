# measure (not built yet)

Compress a copy of a checkpoint and test it. Nothing is trained. (`intervene/` is the other half of the project: it compresses the model and keeps training.)

For each baseline checkpoint, compress a copy of the model (pruning, quantization or low-rank truncation, no fine-tuning) and record the strongest compression that keeps train accuracy above a threshold.

Two questions, both read from the same measurements, one section of the notebook each:

- Are grokked models more compressible than memorizing ones? (the TA's Q1, a reproduction check)
- Does compressibility start changing between `t_mem` and `t_gen`, and does it change earlier or more sharply than weight norm? (Q3)
