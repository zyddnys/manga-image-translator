import numpy as np
import pytest

from manga_translator.config import Config
from manga_translator.detection import ctd


def test_unclip_ratio_defaults_depend_on_detector():
    assert Config().detector.unclip_ratio == 2.3
    assert Config(detector={"detector": "ctd"}).detector.unclip_ratio == 1.5
    assert Config(detector={"detector": "ctd", "unclip_ratio": 2.3}).detector.unclip_ratio == 2.3


@pytest.mark.asyncio
async def test_ctd_expands_boxes_per_request(monkeypatch):
    # Reuse one detector and a synthetic prediction, without loading weights.
    detector = ctd.ComicTextDetector.__new__(ctd.ComicTextDetector)
    detector.input_size = (96, 96)
    detector.device = "cpu"
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    prediction = np.zeros((1, 1, 96, 96), dtype=np.float32)
    prediction[0, 0, 40:56, 32:64] = 1
    monkeypatch.setattr(ctd, "det_rearrange_forward", lambda *args: (prediction, prediction))

    async def box_area(**options):
        config = Config(detector={"detector": "ctd", **options}).detector
        lines, _, _ = await detector._infer(
            image, config.detection_size, config.text_threshold, config.box_threshold, config.unclip_ratio
        )
        assert len(lines) == 1
        return lines[0].area

    original = await box_area()
    assert await box_area(unclip_ratio=2.3) > original
    assert await box_area() == original
