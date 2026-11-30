# Training PERSIST

On Linux, install CUDA-enabled PyTorch and run `python -m pip install -e .` from the repository checkout.

Use the [ClipShots videos](https://github.com/Tangshitao/ClipShots) and separate training and validation annotations. Each JSON object maps a path relative to the video directory to its frame count and zero-based transition intervals:

```json
{
  "example.mp4": {"frame_num": 256, "ast": [[63, 64]], "gst": [[140, 155]]}
}
```

```bash
VIDEOS=/path/to/videos
TRAIN=/path/to/train.json
VAL=/path/to/val.json
RUN=/path/to/output
SEED=11
mkdir -p "$RUN"

python tools/build_frame_index.py --root "$VIDEOS" --ann "$TRAIN" --ann "$VAL" \
  --out-index "$RUN/frames.npz" --out-report "$RUN/frame_index.json" --workers 8

python -m torch.distributed.run --standalone --nproc_per_node=4 tools/train_persist.py \
  --ann "$TRAIN" --video-root "$VIDEOS" --frame-index "$RUN/frames.npz" \
  --model-config configs/persist_train.json --out "$RUN" --seed "$SEED"
```

The command trains for 10 epochs with 56 clips per GPU. Select and export a checkpoint using the validation split:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 tools/validate_checkpoints.py infer \
  --ann "$VAL" --video-root "$VIDEOS" --model-config configs/persist_train.json \
  --weights-dir "$RUN/weights" --out "$RUN/validation"

python tools/validate_checkpoints.py score --ann "$VAL" --model-config configs/persist_train.json \
  --weights-dir "$RUN/weights" --out "$RUN/validation" --export "$RUN/model" --seed "$SEED"

persist_sbd video.mp4 --model "$RUN/model"
```
