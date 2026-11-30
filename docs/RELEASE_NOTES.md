# PERSIST v1.2.0

```bash
python -m pip install "git+https://github.com/linty5/PERSIST.git@v1.2.0"
persist_sbd video.mp4
persist_sbd video.mp4 --ensemble -o results_ensemble
```

- The default checkpoint is seed 11. The optional ensemble averages per-frame
  probabilities from seeds 11, 1 and 21.
- Checkpoints are downloaded from the `v1.2.0` revision on
  [Hugging Face](https://huggingface.co/linty5/PERSIST/tree/v1.2.0).
  GitHub Release provides the same files as a fallback, with size and SHA-256 checks.
- See [Training PERSIST](https://github.com/linty5/PERSIST/blob/v1.2.0/docs/TRAINING.md)
  for the PyTorch training workflow. The
  [research branch](https://github.com/linty5/PERSIST/tree/research) contains the
  original training and evaluation code for reproducing the paper.

See the [usage guide](https://github.com/linty5/PERSIST/blob/v1.2.0/docs/USAGE.md)
for the Python API and offline loading. Code and weights use Apache-2.0.
