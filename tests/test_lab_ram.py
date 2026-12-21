import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from devtools.diagnostics import lab_ram, ram_storage
from mini_llm.checkpoint import save_checkpoint


def checkpoint(path, step):
    path.mkdir()
    for name in ('config.json', 'tokenizer.json'):
        (path / name).write_text('{}')
    save_checkpoint(path, {'a': np.array([step]), 'b': np.array([step])}, {'step': step},
                    {'step': step, 'supervised_tokens_total': 123, 'train_rng_state': {}})
    return path


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(ram_storage, 'capacity', lambda: 2**32)
    with tempfile.TemporaryDirectory(dir=tmp_path) as folder:
        yield checkpoint(tmp_path / 'native', 2), Path(folder)


def test_pin_across_publication(folders, monkeypatch):
    source, folder = folders
    replacement = checkpoint(source.with_name('replacement'), 3)
    copy = shutil.copyfile

    def rotate(src, dst):
        copy(src, dst)
        if src.name == 'a.npy':
            source.rename(source.with_name('old'))
            replacement.rename(source)

    monkeypatch.setattr(shutil, 'copyfile', rotate)
    lab_ram.capture(source, folder)
    target = folder / source.name
    assert np.load(source / 'model_params/b.npy').item() == 3
    for key in ('a', 'b'):
        weight = target / f'model_params/{key}.npy'
        assert not weight.stat().st_mode & 0o222
        assert np.load(weight).item() == 2
    assert not (target / 'optimizer_state').exists()
    assert json.loads((target / 'training_state.json').read_text()) == {'step': 2, 'supervised_tokens_total': 123}


def test_reject_changed_files(folders, monkeypatch):
    source, folder = folders
    copy = shutil.copyfile

    def mutate(src, dst):
        copy(src, dst)
        if src.name == 'a.npy':
            (source / 'training_state.json').write_text('{"step": 4}')

    monkeypatch.setattr(shutil, 'copyfile', mutate)
    with pytest.raises(RuntimeError, match='changed during capture'):
        lab_ram.capture(source, folder)
    assert not list(folder.iterdir())


def test_ram_no_capacity(folders, monkeypatch):
    source, folder = folders
    monkeypatch.setattr(ram_storage, 'capacity', lambda: 0)
    with pytest.raises(MemoryError):
        lab_ram.capture(source, folder)
    assert not list(folder.iterdir())
    assert np.load(source / 'model_params/a.npy').item() == 2


@pytest.mark.parametrize('name', ['native.previous', 'native.pending-123'])
def test_reject_private_save_paths(folders, name):
    source, folder = folders
    with pytest.raises(ValueError, match='main checkpoint'):
        lab_ram.capture(source.with_name(name), folder)
