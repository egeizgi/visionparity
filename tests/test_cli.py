import numpy as np
import pytest
from PIL import Image

from helpers import (to_chw, make_image, to_unit_range, swap_channels, normalize, resize_opencv, resize_pillow)
from visionparity.cli import main

@pytest.fixture
def files(tmp_path):
    img = make_image(0)
    Image.fromarray(img).save(tmp_path / "original.png")
    np.save(tmp_path / "train.npy", to_chw(normalize(to_unit_range(resize_pillow(img, 20)))))
    np.save(tmp_path / "serve.npy", to_chw(to_unit_range(swap_channels(resize_opencv(img, 20)))))
    return tmp_path


def run(files, train, serve):
    return main(["compare", str(files / train), str(files / serve),
                 "--original", str(files / "original.png")])


def test_mismatch(files, capsys):
    assert run(files, "train.npy", "serve.npy") == 1
    assert "MISMATCH  channels: RGB -> BGR" in capsys.readouterr().out

def test_match(files, capsys):
    assert run(files, "train.npy", "train.npy") == 0

def test_missing_file(files, capsys):
    assert run(files, "train.npy", "yok.npy") == 2
    assert "yok.npy" in capsys.readouterr().err

def test_text_file(files, capsys):
    (files / "bad.npy").write_text("hello")

    assert run(files, "bad.npy", "train.npy") == 2
    assert "not a valid .npy file" in capsys.readouterr().err

def test_empty_file(files, capsys):
    (files / "empty.npy").write_bytes(b"")

    assert run(files, "empty.npy", "train.npy") == 2
    assert "not a valid .npy file" in capsys.readouterr().err

def test_npz_file(files, capsys):
    np.savez(files / "many.npz", make_image(0))

    assert run(files, "many.npz", "train.npy") == 2
    assert "not a valid .npy file" in capsys.readouterr().err

def test_original_is_required(files, capsys):
    with pytest.raises(SystemExit):
        main(["compare", "a.npy", "b.npy"])