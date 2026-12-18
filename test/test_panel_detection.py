import cv2
import numpy as np

from manga_translator.utils.panel import get_panels_from_array


def test_panels_found_on_both_opencv_line_shapes():
    # Two stacked panels on a white page; OpenCV 5 changed the line detector output shape.
    img = np.full((600, 400, 3), 255, np.uint8)
    cv2.rectangle(img, (20, 20), (380, 280), (0, 0, 0), 4)
    cv2.rectangle(img, (20, 320), (380, 580), (0, 0, 0), 4)
    panels = get_panels_from_array(img, rtl=True)
    assert len(panels) == 2
