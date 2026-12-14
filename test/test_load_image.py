from PIL import Image

from manga_translator.utils.generic import load_image


def test_grayscale_alpha_is_preserved():
    image = Image.new('LA', (2, 1))
    image.putdata([(0, 0), (40, 255)])

    rgb, alpha = load_image(image)

    assert rgb.tolist() == [[[255, 255, 255], [40, 40, 40]]]
    assert list(alpha.getdata()) == [0, 255]
