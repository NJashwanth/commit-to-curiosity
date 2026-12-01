import numpy as np
import pytest

import metrics


def test_accuracy():
    assert metrics.accuracy([1, 0, 1, 1], [1, 1, 1, 0]) == 0.5
    with pytest.raises(ValueError):
        metrics.accuracy([1, 0], [1])


def test_log_loss_known_value_and_2d_input():
    y = np.array([1, 0])
    p = np.array([0.8, 0.4])
    expected = -(np.log(0.8) + np.log(0.6)) / 2
    assert metrics.log_loss(y, p) == pytest.approx(expected)
    assert metrics.log_loss(y, np.column_stack([1 - p, p])) == pytest.approx(expected)


def test_log_loss_clips_certain_mistakes():
    assert np.isfinite(metrics.log_loss([1], [0.0]))


def test_rmse_and_r2():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.rmse(y, y) == 0.0
    assert metrics.rmse(y, y + 2) == pytest.approx(2.0)
    assert metrics.r2(y, y) == 1.0
    assert metrics.r2(y, np.full(4, y.mean())) == pytest.approx(0.0)


def test_r2_constant_target():
    assert metrics.r2([2, 2], [2, 2]) == 1.0
    assert metrics.r2([2, 2], [1, 3]) == 0.0


def test_split_sizes_and_seed():
    X = np.arange(40).reshape(20, 2)
    y = np.arange(20)
    Xtr, Xte, ytr, yte = metrics.train_test_split(X, y, test_size=0.25, seed=1)
    assert len(Xte) == 5 and len(Xtr) == 15
    assert sorted(np.concatenate([ytr, yte])) == list(range(20))
    np.testing.assert_array_equal(Xtr[:, 0] // 2, ytr)
    again = metrics.train_test_split(X, y, test_size=0.25, seed=1)
    np.testing.assert_array_equal(again[3], yte)


def test_stratified_split_keeps_class_share():
    y = np.array([0] * 80 + [1] * 20)
    X = np.zeros((100, 1))
    _, _, ytr, yte = metrics.train_test_split(X, y, test_size=0.25, seed=0, stratify=True)
    assert np.sum(yte == 1) == 5 and np.sum(yte == 0) == 20
    assert len(ytr) == 75


def test_split_rejects_bad_sizes():
    with pytest.raises(ValueError):
        metrics.train_test_split(np.zeros((4, 1)), np.zeros(4), test_size=1.0)
    with pytest.raises(ValueError, match="empty"):
        metrics.train_test_split(np.zeros((1, 1)), np.zeros(1), test_size=0.5)
