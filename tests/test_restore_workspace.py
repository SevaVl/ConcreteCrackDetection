from hashlib import sha256
import json
import stat
from zipfile import ZipFile, ZipInfo

import pytest

from restore_workspace import LICENSE_FILES, MANIFEST, WorkspaceError, restore_workspace


IMAGE = "data/processed/" + "a" * 32 + ".png"
SPLIT = "reports/split/20261214T150816Z-" + "a" * 32 + "/summary.json"


def make_package(parent, *, extra=None, bad_file=False, symlink=False):
    payload = {
        IMAGE: b"test image bytes",
        SPLIT: b"{}",
        **{f"data/metadata/{name}": b"metadata" for name in (
            "dataset.csv", "preprocessing.csv", "split_state.json", "split_visual_audit.json",
        )},
        **{name: b"attribution" for name in LICENSE_FILES},
    }
    if extra:
        payload[extra] = b"unexpected"
    hashes = {name: sha256(value).hexdigest() for name, value in payload.items()}
    if bad_file:
        hashes[IMAGE] = "0" * 64
    package = parent / "Пакет проверки.zip"
    with ZipFile(package, "w") as archive:
        for name, value in payload.items():
            if name == IMAGE and symlink:
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(entry, value)
            else:
                archive.writestr(name, value)
        archive.writestr(MANIFEST, json.dumps({"version": 1, "sha256": hashes}))
    expected = sha256(package.read_bytes()).hexdigest()
    root = parent / "Тестовый проект"
    root.mkdir()
    (root / "app.py").touch()
    return package, expected, root


def test_restores_only_verified_data_and_reports(tmp_path):
    package, expected, root = make_package(tmp_path)
    assert restore_workspace(package, expected, root, verify_only=True) == 9
    assert not (root / "data").exists()
    assert restore_workspace(package, expected, root) == 9
    assert (root / IMAGE).read_bytes() == b"test image bytes"
    assert (root / SPLIT).is_file()
    assert not (root / "licenses").exists()
    with pytest.raises(WorkspaceError, match="уже существует"):
        restore_workspace(package, expected, root)
    assert (root / IMAGE).read_bytes() == b"test image bytes"


@pytest.mark.parametrize("name", ["../outside", "data/raw/../../app.py",
                                  "Z:/elsewhere", f"{IMAGE}:stream", f"{IMAGE}."])
def test_rejects_unsafe_paths(tmp_path, name):
    package, expected, root = make_package(tmp_path, extra=name)
    with pytest.raises(WorkspaceError, match="недопустимое имя"):
        restore_workspace(package, expected, root)
    assert list(root.iterdir()) == [root / "app.py"]


def test_rejects_zip_symlink(tmp_path):
    package, expected, root = make_package(tmp_path, symlink=True)
    with pytest.raises(WorkspaceError, match="недопустимое имя"):
        restore_workspace(package, expected, root)
    assert not (root / "data").exists()


def test_rejects_wrong_archive_checksum(tmp_path):
    package, _, root = make_package(tmp_path)
    with pytest.raises(WorkspaceError, match="Внешняя контрольная сумма"):
        restore_workspace(package, "0" * 64, root)
    assert not (root / "data").exists()


def test_rejects_wrong_internal_checksum_without_publishing_files(tmp_path):
    package, expected, root = make_package(tmp_path, bad_file=True)
    with pytest.raises(WorkspaceError, match="Контрольная сумма файла"):
        restore_workspace(package, expected, root)
    assert list(root.iterdir()) == [root / "app.py"]


def test_rolls_back_if_reports_cannot_be_installed(tmp_path, monkeypatch):
    package, expected, root = make_package(tmp_path)
    rename = type(root).rename

    def failed_rename(path, target):
        if target == root / "reports":
            raise PermissionError("test")
        return rename(path, target)

    monkeypatch.setattr(type(root), "rename", failed_rename)
    with pytest.raises(PermissionError):
        restore_workspace(package, expected, root)
    assert list(root.iterdir()) == [root / "app.py"]
