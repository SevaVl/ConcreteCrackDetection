"""Атомарная запись файлов проекта."""

import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def atomic_output(path: Path, *, binary: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"mode": "wb"} if binary else {
        "mode": "w", "encoding": "utf-8", "newline": "",
    }
    temp_path = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp",
            delete=False, **options,
        ) as stream:
            temp_path = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temp_path.replace(path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def write_csv(path: Path, columns, rows) -> None:
    with atomic_output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    with atomic_output(path) as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


class LeaseBusy(OSError):
    """Каталог уже занят операцией в другом запуске."""


@contextmanager
def file_lease(path: Path):
    """Удерживать блокировку до закрытия дескриптора или выхода процесса."""
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise LeaseBusy from error
        yield stream
