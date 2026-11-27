# -*- coding: utf-8 -*-
"""分块推理的纯 CPU 单测：上下文只帮网络看邻居，写回必须是逐像素无缝的。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from app.enhance import Enhancer  # noqa: E402

SCALE = 2


def _to_uint8(pred: torch.Tensor) -> np.ndarray:
    return pred[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()


def _to_uint8_batch(pred: torch.Tensor) -> np.ndarray:
    return pred.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).numpy()


def _nearest_model(data: torch.Tensor) -> torch.Tensor:
    """假模型：最近邻放大。每个像素只由它自己决定，所以「裁块 + 写回」必须与整张一致。"""
    return torch.nn.functional.interpolate(data, scale_factor=SCALE, mode="nearest")


def _enhancer() -> Enhancer:
    return object.__new__(Enhancer)  # 不加载模型，只用分块方法


def _stack(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0).float()


class TiledWritebackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enhancer = _enhancer()

    def test_flat_image_stays_flat(self) -> None:
        array = np.full((9, 9, 3), 0.5, dtype=np.float32)
        out = self.enhancer._tiled(_nearest_model, _stack(array), 4, 2, SCALE, _to_uint8)
        self.assertEqual(out.shape, (9 * SCALE, 9 * SCALE, 3))
        self.assertTrue((out == 128).all(), np.unique(out))

    def test_tiling_is_invisible_when_the_model_is_per_pixel(self) -> None:
        """多块拼接的结果必须和整张一次算完逐像素相同——漏写、错位、重叠都会被这条抓住。"""
        rng = np.random.default_rng(3)
        array = (rng.random((13, 19, 3)) * 0.8 + 0.1).astype(np.float32)
        data = _stack(array)
        reference = _to_uint8(_nearest_model(data))
        for tile, pad in ((4, 0), (4, 2), (8, 3), (5, 1)):
            out = self.enhancer._tiled(_nearest_model, data, tile, pad, SCALE, _to_uint8)
            self.assertTrue(
                np.array_equal(out, reference), "tile=%d pad=%d 与整张不一致" % (tile, pad)
            )

    def test_single_tile_covers_small_image(self) -> None:
        array = np.full((3, 5, 3), 0.25, dtype=np.float32)
        out = self.enhancer._tiled(_nearest_model, _stack(array), 64, 0, SCALE, _to_uint8)
        self.assertEqual(out.shape, (6, 10, 3))
        self.assertTrue((out == 64).all())

    def test_batch_matches_single(self) -> None:
        rng = np.random.default_rng(7)
        array = (rng.random((8, 10, 3)) * 0.6 + 0.2).astype(np.float32)
        single = self.enhancer._tiled(_nearest_model, _stack(array), 4, 2, SCALE, _to_uint8)
        stacked = np.stack([array, array * 0.5])
        data = torch.from_numpy(stacked.transpose(0, 3, 1, 2).copy()).float()
        batch = self.enhancer._tiled_batch(_nearest_model, data, 4, 2, SCALE, _to_uint8_batch)
        self.assertEqual(batch.shape[0], 2)
        self.assertTrue(np.array_equal(batch[0], single))
        self.assertTrue(np.array_equal(batch[1], _to_uint8(_nearest_model(data[1:2]))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
