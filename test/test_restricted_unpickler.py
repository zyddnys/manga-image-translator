import io
import os
import pickle
from fractions import Fraction

import pytest
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from manga_translator.mode.share import restricted_loads


class _DisallowedPayload:
    def __reduce__(self):
        return (os.system, ('echo disallowed',))


def test_restricted_loads_allows_fraction():
    value = Fraction(3, 4)

    loaded = restricted_loads(pickle.dumps(value))

    assert isinstance(loaded, Fraction)
    assert loaded == value


def test_restricted_loads_allows_pil_image_with_ifdrational():
    rational = IFDRational(300, 1)
    loaded_rational = restricted_loads(pickle.dumps(rational))
    assert isinstance(loaded_rational, IFDRational)
    assert loaded_rational == rational

    image = Image.new('RGB', (4, 4), color='white')
    buffer = io.BytesIO()
    image.save(buffer, format='TIFF', dpi=(300, 300))
    buffer.seek(0)
    tiff_image = Image.open(buffer)
    tiff_image.load()

    loaded = restricted_loads(pickle.dumps({'image': tiff_image}))

    assert loaded['image'].size == (4, 4)
    assert loaded['image'].info['dpi'] == (300.0, 300.0)


def test_restricted_loads_rejects_disallowed_reduce_payload():
    payload = pickle.dumps(_DisallowedPayload())

    with pytest.raises(pickle.UnpicklingError, match='is not allowed'):
        restricted_loads(payload)


@pytest.mark.parametrize(
    'module, name',
    [
        ('os', 'system'),
        ('subprocess', 'Popen'),
        ('fractions', 'sys'),
        ('fractions', 'operator'),
    ],
)
def test_restricted_loads_rejects_disallowed_classes(module, name):
    payload = f'c{module}\n{name}\n.'.encode('ascii')

    with pytest.raises(
        pickle.UnpicklingError,
        match=f'Deserialization of {module}\\.{name} is not allowed',
    ):
        restricted_loads(payload)
