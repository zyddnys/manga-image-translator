import json
import tomllib
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from manga_translator.config import Config, OcrConfig
from manga_translator.ocr.model_48px import Model48pxOCR
from manga_translator.utils import Quadrilateral


@pytest.mark.parametrize("extension, loads", [("json", json.loads), ("toml", tomllib.loads)])
def test_ocr_probability_examples(extension, loads):
    path = Path(__file__).resolve().parents[1] / "examples" / f"config-example.{extension}"
    example = loads(path.read_text(encoding="utf-8"))
    assert "prob" in example["ocr"]
    assert Config(**example).ocr.prob in (None, 0.2)
    example["ocr"]["prob"] = 0
    assert Config(**example).ocr.prob == 0


@pytest.mark.asyncio
async def test_zero_probability_threshold_keeps_low_confidence_line():
    # Exercise the real line filter without loading the recognition model.
    ocr = Model48pxOCR.__new__(Model48pxOCR)
    ocr.use_gpu = False
    ocr.logger = Mock()
    ocr.model = Mock(dictionary=["A"])
    colors = np.zeros((1, 3))
    flags = np.zeros((1, 2))
    ocr.model.infer_beam_batch_tensor.return_value = [([0], 0.021, colors, colors, flags, flags)]
    image = np.zeros((48, 96, 3), dtype=np.uint8)
    line = Quadrilateral(np.array([[0, 0], [95, 0], [95, 47], [0, 47]]), "", 1)

    assert await ocr._infer(image, [line], OcrConfig()) == []
    assert await ocr._infer(image, [line], OcrConfig(prob=0)) == [line]
    assert line.text == "A"
