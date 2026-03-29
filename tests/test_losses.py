from __future__ import annotations

import unittest

import torch

from dr_qwen.losses import build_class_weights
from dr_qwen.losses import labels_to_ordinal


class LossHelpersTest(unittest.TestCase):
    def test_labels_to_ordinal(self) -> None:
        labels = torch.tensor([0, 2, 4], dtype=torch.long)
        ordinal = labels_to_ordinal(labels, num_classes=5)
        expected = torch.tensor(
            [
                [0, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 1],
            ],
            dtype=torch.float32,
        )
        self.assertTrue(torch.equal(ordinal, expected))

    def test_class_weight_modes_return_correct_shape(self) -> None:
        weights = build_class_weights([73, 7, 7, 7, 6], mode="effective_num")
        self.assertEqual(tuple(weights.shape), (5,))


if __name__ == "__main__":
    unittest.main()
