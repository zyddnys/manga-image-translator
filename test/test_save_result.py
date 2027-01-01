import pytest
from PIL import Image

from manga_translator.save import FormatNotSupportedException, save_result
from manga_translator.utils import Context


@pytest.mark.parametrize('name, image_format', [
    ('page.jpg', 'JPEG'),
    ('page.JPG', 'JPEG'),
    ('page.Jpeg', 'JPEG'),
    ('page.PNG', 'PNG'),
    ('page.WebP', 'WEBP'),
])
def test_save_result_ignores_extension_case(tmp_path, name, image_format):
    dest = tmp_path / name

    save_result(Image.new('RGBA', (8, 8), 'white'), str(dest), Context(save_quality=100))

    with Image.open(dest) as saved:
        assert saved.format == image_format


def test_save_result_rejects_unknown_extension(tmp_path):
    with pytest.raises(FormatNotSupportedException):
        save_result(Image.new('RGB', (8, 8)), str(tmp_path / 'page.xyz'), Context(save_quality=100))
