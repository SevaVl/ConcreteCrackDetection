"""Verify and restore a ConcreteCrackDetection workspace package."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


MANIFEST = "workspace-manifest.json"
DIRECTORIES = ("data", "reports")
LICENSE_FILES = {
    "licenses/ATTRIBUTION.md",
    "licenses/CC-BY-4.0.txt",
    "licenses/CDLA-Permissive-2.0.txt",
}
SHA256 = re.compile(r"[a-f0-9]{64}")
IMAGE_ID = r"[a-f0-9]{32}"
RUN_ID = r"\d{8}T\d{6}Z-[a-f0-9]{32}"
DATA_PATH = re.compile(
    rf"data/(?:(?:raw|processed)/{IMAGE_ID}\.png|metadata/(?:"
    rf"dataset\.csv|preprocessing\.csv|split_state\.json|split_visual_audit\.json|"
    rf"batch_provenance/{IMAGE_ID}\.json))"
)
REPORT_PATH = re.compile(
    rf"reports/(?:"
    rf"split/{RUN_ID}/(?:assignments\.csv|excluded\.csv|summary\.json)|"
    rf"training/{RUN_ID}/(?:config\.json|summary\.json|history\.csv|training\.log)|"
    rf"evaluation/{RUN_ID}/(?:config\.json|summary\.json|metrics\.json|evaluation\.log|"
    rf"(?:classification_report|confusion_matrix|precision_recall_curve|predictions|roc_curve)\.csv|"
    rf"plots/(?:confusion_matrix|crack_distribution|precision_recall_curve|roc_curve|validation_vs_test)\.png))"
)
MAX_FILES = 4000
MAX_FILE_BYTES = 25 * 1024**2
MAX_TOTAL_BYTES = 500 * 1024**2


class WorkspaceError(ValueError):
    """The package or the target checkout cannot be used safely."""


def _unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise WorkspaceError("В манифесте повторяется ключ.")
        result[key] = value
    return result


def _read_manifest(archive):
    entries = archive.infolist()
    if len(entries) > MAX_FILES or sum(info.file_size for info in entries) > MAX_TOTAL_BYTES:
        raise WorkspaceError("Превышен допустимый размер пакета рабочего состояния.")
    names = set()
    for info in entries:
        name = info.filename
        allowed = name in LICENSE_FILES or name == MANIFEST
        allowed = allowed or DATA_PATH.fullmatch(name) or REPORT_PATH.fullmatch(name)
        mode = (info.external_attr >> 16) & 0xFFFF
        if (not allowed or name != info.orig_filename or info.is_dir()
                or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
                or info.flag_bits & 1 or info.file_size > MAX_FILE_BYTES):
            raise WorkspaceError("Архив содержит недопустимое имя, файл или тип записи.")
        if name in names:
            raise WorkspaceError("Архив содержит повторяющиеся имена файлов.")
        names.add(name)
    if not {MANIFEST, *LICENSE_FILES} <= names:
        raise WorkspaceError("В архиве отсутствует манифест или сведения о лицензиях.")
    payload = json.loads(archive.read(MANIFEST), object_pairs_hook=_unique_mapping)
    if not isinstance(payload, dict) or type(payload.get("version")) is not int or payload["version"] != 1:
        raise WorkspaceError("Версия манифеста рабочего состояния не поддерживается.")
    hashes = payload.get("sha256")
    if not isinstance(hashes, dict) or hashes.keys() != names - {MANIFEST} or any(
        not isinstance(value, str) or not SHA256.fullmatch(value) for value in hashes.values()
    ):
        raise WorkspaceError("Перечень файлов и SHA-256 в манифесте не совпадает с архивом.")
    required = {
        "data/metadata/dataset.csv", "data/metadata/preprocessing.csv",
        "data/metadata/split_state.json", "data/metadata/split_visual_audit.json",
    }
    if not required <= names or not any(name.startswith("reports/split/") for name in names):
        raise WorkspaceError("Отсутствуют обязательные метаданные или отчёт разделения.")
    return hashes


def _transfer_files(archive, hashes, staging=None):
    for name, expected in hashes.items():
        with archive.open(name) as source:
            if staging is None or name in LICENSE_FILES:
                digest = file_digest(source, "sha256").hexdigest()
            else:
                destination = staging / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                digest = sha256()
                with destination.open("xb") as file:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        file.write(chunk)
                digest = digest.hexdigest()
        if digest != expected:
            raise WorkspaceError(f"Контрольная сумма файла не совпала ({name}).")


def _install(archive, hashes, root):
    if not (root / "app.py").is_file():
        raise WorkspaceError("Папка установки не содержит app.py.")
    lock = root / ".workspace-restore.lock"
    try:
        handle = lock.open("xb")
    except FileExistsError as error:
        raise WorkspaceError("В этой папке уже начато восстановление.") from error
    try:
        for name in DIRECTORIES:
            target = root / name
            if target.exists() or target.is_symlink() or target.is_junction():
                raise WorkspaceError(
                    f"Папка {name}/ уже существует. Восстанавливайте данные в отдельной чистой копии."
                )
        with TemporaryDirectory(prefix=".workspace-restore-", dir=root) as temp:
            staging = Path(temp)
            _transfer_files(archive, hashes, staging)
            moved = []
            try:
                for name in DIRECTORIES:
                    (staging / name).rename(root / name)
                    moved.append(name)
            except BaseException:
                for name in reversed(moved):
                    (root / name).rename(staging / name)
                raise
    finally:
        handle.close()
        lock.unlink()


def restore_workspace(path, expected, root, *, verify_only=False):
    expected = expected.strip().lower()
    if not SHA256.fullmatch(expected):
        raise WorkspaceError("Укажите SHA-256 архива в виде 64 шестнадцатеричных символов.")
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise WorkspaceError("Внешняя контрольная сумма архива не совпала.")
        source.seek(0)
        with ZipFile(source) as archive:
            hashes = _read_manifest(archive)
            if verify_only:
                _transfer_files(archive, hashes)
            else:
                _install(archive, hashes, root)
    return len(hashes)


def main():
    parser = argparse.ArgumentParser(description="Проверка и восстановление рабочего состояния.")
    parser.add_argument("archive", type=Path, help="Путь к архиву рабочего состояния")
    parser.add_argument("--sha256", required=True, help="Опубликованная контрольная сумма архива")
    parser.add_argument("--verify-only", action="store_true", help="Проверить без распаковки")
    args = parser.parse_args()
    try:
        count = restore_workspace(args.archive, args.sha256, Path(__file__).resolve().parent,
                                  verify_only=args.verify_only)
    except (OSError, ValueError, BadZipFile, RuntimeError) as error:
        parser.exit(1, f"Ошибка восстановления. {error}\n")
    print(f"Проверено файлов: {count}." if args.verify_only else
          f"Рабочее состояние восстановлено. Проверено файлов: {count}.")


if __name__ == "__main__":
    main()
