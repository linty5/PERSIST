"""Unit tests for the training modules.

Author: Tingyu Lin, Computer Vision Lab, TU Wien.
"""

import numpy as np
import pytest
import torch

from persist_sbd.train import augment, metric, optim, windows


def test_windows_fast_labels_equal_full_labels():
    rng = np.random.RandomState(0)
    frame_num = 5000
    ast = sorted(int(x) for x in rng.choice(frame_num - 2, 60, replace=False))
    ast = [[s, s + 1] for s in ast]
    gst = []
    for s in sorted(int(x) for x in rng.choice(frame_num - 60, 25, replace=False)):
        gst.append([s, s + int(rng.randint(2, 50))])
    fast = windows.VideoLabels(frame_num, ast, gst)
    for start in range(0, frame_num - 63, 64):
        a = fast.clip(start, start + 63)
        b = windows.build_clip_labels(frame_num, ast, gst, start, start + 63)
        for k in ("gt_labels", "gt_start", "gt_end", "gt_soft"):
            assert a[k].dtype == np.float32 and np.array_equal(a[k], b[k]), (start, k)


def test_training_crop_uses_full_field():
    import cv2

    rng = np.random.RandomState(13)
    for h, w in [(128, 128), (75, 139), (139, 75), (9, 7)]:
        frames = [rng.randint(256, size=(h, w, 3)).astype(np.uint8) for _ in range(2)]
        scale = 128 / min(h, w)
        nh, nw = int(h * scale + 0.5), int(w * scale + 0.5)
        resized = [cv2.resize(f, (nw, nh), interpolation=cv2.INTER_LINEAR) for f in frames]
        dx, dy = (nw - 102) // 4, (nh - 102) // 4
        for pos, (x, y) in enumerate([(0, 0), (4*dx, 0), (0, 4*dy), (4*dx, 4*dy), (2*dx, 2*dy)]):
            small = [cv2.resize(f[y:y+102, x:x+102], (112, 112), interpolation=cv2.INTER_LINEAR) for f in resized]
            assert np.array_equal(augment.train_geometry(frames, 1, pos), small)
            actual = augment.train_geometry(frames, 1, pos, low_resolution=True)
            expected = []
            for f in resized:
                grid = cv2.resize(f[y:y+102, x:x+102], (5, 5), interpolation=cv2.INTER_AREA)
                expected.append(cv2.resize(grid, (112, 112), interpolation=cv2.INTER_LINEAR))
            assert np.array_equal(actual, expected)
            p = dict(size_index=1, position_index=pos, low_resolution=True, b=.8, c=.7, s=1.1, h=.03)
            order = [2, 3, 0, 1]
            full = augment.train_clip(frames, order, p)
            jittered = augment.color_jitter(expected, order, p["b"], p["c"], p["s"], p["h"])
            assert np.array_equal(full, augment.to_cthw(jittered))
    with pytest.raises(ValueError):
        augment.train_geometry(frames, 0, 0, low_resolution=True)


def test_crop_draws_are_deterministic():
    import hashlib

    for seed in (11, 1, 21):
        n = np.zeros(3, dtype=int)
        for index in range(4096):
            epoch = index % 10
            p = augment.draw_params(seed, epoch, index)
            assert p == augment.draw_params(seed, epoch, index)
            low = p["low_resolution"]
            key = ("persist-train-aug|%d|%d|%d" % (seed, epoch, index)).encode("ascii")
            bits = hashlib.blake2b(key, digest_size=48).digest()[0] % 4
            assert p["size_index"] == bits % 2 and low == (bits == 3)
            n[p["size_index"] + int(low)] += 1
        assert np.all(np.abs(n / n.sum() - [.5, .25, .25]) < .03)


def test_hard_cut_marks_six_frames():
    lab = windows.build_clip_labels(200, [[100, 101]], [], 64, 127)
    assert int(lab["gt_labels"].sum()) == 6
    assert list(np.flatnonzero(lab["gt_labels"]) + 64) == [98, 99, 100, 101, 102, 103]


def test_enumerate_windows_and_scored_span():
    videos = [("a", 63, [], []), ("b", 64, [], []), ("c", 200, [], [])]
    vidx, starts = windows.enumerate_windows(videos, 64, 64)
    assert vidx.tolist() == [1, 2, 2, 2] and starts.tolist() == [0, 0, 64, 128]
    assert windows.last_scored_frame_count(63) == 0
    assert windows.last_scored_frame_count(64) == 64
    assert windows.last_scored_frame_count(200) == 192


def _reference_scenes(predictions):
    scenes = []
    t, t_prev, start = -1, 0, 0
    i = 0
    for i, t in enumerate(predictions):
        if t_prev == 1 and t == 0:
            start = i
        if t_prev == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        t_prev = t
    if t == 0:
        scenes.append([start, i])
    return np.array(scenes or [[0, len(predictions) - 1]], dtype=np.int32)


def test_predictions_to_scenes_equals_reference():
    rng = np.random.RandomState(1)
    cases = [np.zeros(1, np.uint8), np.ones(1, np.uint8), np.zeros(9, np.uint8), np.ones(9, np.uint8),
             np.array([1, 0, 0, 1, 1, 0], np.uint8), np.array([0, 1, 0, 1, 0, 1], np.uint8)]
    for n in (2, 3, 17, 300):
        for p in (0.02, 0.3, 0.7, 0.98):
            for _ in range(40):
                cases.append((rng.rand(n) < p).astype(np.uint8))
    for c in cases:
        assert np.array_equal(metric.predictions_to_scenes(c), _reference_scenes(c)), c.tolist()


def test_metric_thresholds_and_perfect_prediction():
    assert len(metric.VAL_THRESHOLDS) == 42 and metric.VAL_THRESHOLDS[0] == 0.02 and metric.VAL_THRESHOLDS[-1] == 0.95
    probs = np.zeros(300, np.float32)
    probs[100:102] = 0.9
    assert metric.score_video(probs, [[100, 101]], 0.5) == (1, 0, 0)
    assert metric.score_video(np.zeros(300, np.float32), [[100, 101]], 0.5) == (0, 0, 1)


def test_learning_rate_and_groups():
    optimizer = optim.build_optimizer(torch.nn.Linear(1, 1))
    schedule = optim.RecipeSchedule(optimizer, iters_per_epoch=4)
    rates = []
    for epoch in range(10):
        rates.append([])
        for _ in range(4):
            rates[epoch].append(optimizer.param_groups[0]["lr"])
            schedule.step_iter()
        schedule.step_epoch()
    assert rates[0] == pytest.approx([0.003, 0.012, 0.021, 0.03])
    assert [rates[epoch][0] for epoch in (1, 2, 5, 9)] == pytest.approx([0.03, 0.015, 0.0075, 0.00375])
    assert optim.group_of("cls_head.logit_bias") == ("logit_", 0.1, 0.0)
    assert optim.group_of("cls_head.log_temperature")[0] is None
    assert optim.group_of("cls_head.seq_siren_cond_proj.0.weight")[0] == "seq_siren_cond_proj"
    assert optim.group_of("backbone.transnet_backbone.slow_stages.0.x")[0] is None
    assert optim.iters_per_epoch(23, 4, 4) == 2
    idx = [optim.epoch_indices(23, 11, 0, 4, r) for r in range(4)]
    assert all(len(i) == 6 for i in idx)
    assert {i for rank_indices in idx for i in rank_indices} == set(range(23))
