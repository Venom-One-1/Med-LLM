from __future__ import annotations

import unittest

from PIL import Image

from dr_qwen.preprocessing import FundusEvalTransform
from dr_qwen.preprocessing import crop_black_border


class PreprocessingTest(unittest.TestCase):
    def test_crop_black_border_reduces_canvas(self) -> None:
        image = Image.new("RGB", (100, 100), (0, 0, 0))
        for x in range(20, 80):
            for y in range(20, 80):
                image.putpixel((x, y), (255, 0, 0))
        cropped = crop_black_border(image)
        self.assertLess(cropped.width, image.width)
        self.assertLess(cropped.height, image.height)

    def test_eval_transform_outputs_square(self) -> None:
        image = Image.new("RGB", (120, 80), (255, 0, 0))
        transform = FundusEvalTransform(image_size=64, crop_black_border_enabled=False)
        transformed = transform(image)
        self.assertEqual(transformed.size, (64, 64))


if __name__ == "__main__":
    unittest.main()
