# ALFWorld single GPU evaluation

This optional runner uses AdaMEM's upstream implementation with local adapters. The self-contained packing demo does not require the ALFWorld runtime.

The recorded RTX 5070 run saved **513 complete batches**: 297 for training-set trajectory collection, 108 for seen evaluation, and 108 for unseen evaluation. The first saved training batch was written on December 15 at 20:06:53 and the final summary on December 18 at 12:35:31 (UTC+8, 2026). The resulting **64.5-hour wall-clock span** includes pauses and restarts. It is measured from the first saved output rather than estimated from GPU utilization. Completed batch outputs are checked against the manifest and reused on resume.

| Mode | Seen local | Seen paper | Unseen local | Unseen paper |
|---|---:|---:|---:|---:|
| No memory | 23.33 ± 1.65% | 45.2% | 21.14 ± 2.83% | 46.8% |
| Synapse | 23.10 ± 2.18% | 52.1% | 17.91 ± 2.99% | 52.2% |
| AdaMEM-LOW | 30.24 ± 0.41% | 54.0% | 21.89 ± 1.14% | 58.2% |

Mean and sample standard deviation use seeds 42, 43, and 44. The reference is the Qwen result in paper Table 1. On unseen, 49 matched episodes succeeded only with LOW and 46 succeeded only without memory. The local protocol uses Q4_K_M policy weights, a 0.6B Q8_0 embedding model, 256 generated tokens per call, and 849 local training successes. The paper uses a 4B embedding model, a 2048-token generation limit, and 1,596 training successes. The effects of individual differences were not isolated. [Full summary](../benchmarks/alfworld-full-q4.json) · [Paper](https://proceedings.mlr.press/v306/zhang26cn.html)

## Runner setup

The recorded setup used Ubuntu 22.04 WSL2, ALFWorld 0.4.2, TextWorld 1.8.0, Fast Downward 20.6.4, and Windows llama.cpp b9000. This workflow requires manual environment and model provisioning. See [the recorded environment and data layout](alfworld-local-notes.md) and the [official ALFWorld installation documentation](https://github.com/alfworld/alfworld). A fresh full ALFWorld run is outside the lightweight CI workflow.

In WSL, from the source directory, fetch the exact upstream snapshot before preparing experiment worktrees.

```bash
git clone https://github.com/yunx-z/AdaMEM.git .scratch-upstream
git -C .scratch-upstream checkout --detach 4ea93e239f8dbec2fa6013a28bc8555419037e12
bash replaymem/alfworld/run.sh full plan
```

`plan` uses the provisioned ALFWorld data and should list 3,553 training, 140 seen, and 134 unseen games. With both local endpoints ready, run from the same WSL directory.

```bash
bash replaymem/alfworld/run.sh full all --name full-q4
```

The runner saves complete batches in `.build/alfworld/full/full-q4/blocks/`. Repeating the command with the same protocol resumes from the last saved batch. The `train`, `index`, and `eval` stages can also be run separately. The same run name keeps the prior protocol and resumes its results. A fresh name starts an independent run.
