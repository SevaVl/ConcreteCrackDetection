"""Независимая проверка ZIP датасета средствами стандартной библиотеки."""

import argparse
import csv
import io
import json
import re
from collections import Counter
from hashlib import file_digest
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import BadZipFile, ZipFile
from zlib import error as DecompressionError

VERSION = 1
SHA256 = re.compile(r"[0-9a-f]{64}")
IMAGE_ID = re.compile(r"[0-9a-f]{32}")
CLASSES = {"no_crack": 0, "crack": 1}
SPLITS = ("train", "validation", "test")
LAYOUTS = ("split", "class", "flat")
REQUIRED = {
    "README.md", "DATASET_CARD.md", "manifest.json", "dataset.csv", "provenance.csv",
    "licenses/ATTRIBUTION.md", "checksums.sha256", "verify_export.py",
}
ORIGIN_FIELDS = tuple("""
    file_name class_name source source_url license acquisition_url publication source_version
    source_image_id group_id grouping_evidence source_filename derivative_id crop_xyxy
    crop_coordinates_relative_to upstream_tile_row upstream_tile_col input_file input_sha256
    annotation_file annotation_sha256 sha256 proposed_split comment pixel_sha256
    input_pixel_sha256 phash63 input_phash63
""".split())


class VerificationError(ValueError):
    """Содержимое архива не соответствует формату экспорта."""


def safe_member(name):
    parts = name.split("/")
    return all(
        part not in {"", ".", ".."} and not part.endswith((".", " "))
        and not PureWindowsPath(part).is_reserved()
        and not re.search(r'[<>:"\\|?*\x00-\x1f]', part)
        for part in parts
    )


def image_member(layout, variant, label, split, filename):
    if layout == "split":
        return f"{variant}/{split}/{label}/{filename}"
    if layout == "class":
        return f"{variant}/{label}/{filename}"
    return f"{variant}/{filename}"


def _require(condition, explanation):
    if not condition:
        raise VerificationError(explanation)


def _csv(archive, name, columns):
    with archive.open(name) as stream, io.TextIOWrapper(stream, encoding="utf-8", newline="") as text:
        reader = csv.DictReader(text)
        headers = reader.fieldnames or []
        _require(set(columns) <= set(headers) and len(headers) == len(set(headers)),
                 f"Обязательные столбцы отсутствуют или повторяются: {name}.")
        rows = list(reader)
        _require(all(None not in row and None not in row.values() for row in rows),
                 f"В файле {name} нарушена структура CSV.")
        return rows


def _indexed(rows, name):
    result = {row["image_id"]: row for row in rows}
    _require(len(result) == len(rows) and all(IMAGE_ID.fullmatch(key) for key in result),
             f"Некорректные или повторяющиеся image_id: {name}.")
    return result


def _check_catalog(archive, manifest, hashes):
    options = manifest["options"]
    layout, raw, png = (options[key] for key in ("layout", "originals", "processed"))
    _require(layout in LAYOUTS and type(raw) is bool and type(png) is bool and (raw or png),
             "Некорректный вариант экспорта.")
    _require(type(options["reports"]) is bool and
             ({"reports/split.json", "reports/preprocessing.json"} & hashes.keys()) ==
             ({"reports/split.json", "reports/preprocessing.json"} if options["reports"] else set()),
             "Дополнительные отчёты расходятся с параметрами экспорта.")
    dataset = _indexed(_csv(archive, "dataset.csv", (
        "image_id", "label", "split", "filename", "source", "license", "source_url", "group_id",
        "source_image_id", "filepath", "processed_filepath", "hash", "processed_hash",
    )), "dataset.csv")
    origins = _indexed(_csv(archive, "provenance.csv", ("image_id", *ORIGIN_FIELDS)), "provenance.csv")
    _require(bool(dataset) and len(dataset) == manifest["image_count"] and dataset.keys() == origins.keys(),
             "Каталог и происхождение расходятся по составу.")
    _require(png == ("preprocessing.csv" in hashes), "Наличие preprocessing.csv расходится с параметрами.")
    processing = _indexed(_csv(archive, "preprocessing.csv", (
        "image_id", "source_filepath", "processed_filepath", "original_hash", "processed_hash",
        "processing_parameters", "processing_status",
    )), "preprocessing.csv") if png else {}
    _require(not png or dataset.keys() == processing.keys(), "В preprocessing.csv отсутствуют записи.")

    seen = set()
    groups = {}
    owners = {}
    per_split = {name: Counter() for name in SPLITS}
    split_groups = {name: set() for name in SPLITS}
    split_sources = {name: set() for name in SPLITS}
    evidence = {entry["source"]: entry for entry in manifest["licenses"]}
    for image_id, row in dataset.items():
        label, split, group = (row[key] for key in ("label", "split", "group_id"))
        _require(label in CLASSES and split in SPLITS and group and row["source_image_id"],
                 f"Не хватает класса, роли или происхождения для {image_id}.")
        _require(groups.setdefault(group, split) == split, f"Группа {group} встречается в разных выборках.")
        per_split[split][label] += 1
        split_groups[split].add(group)
        split_sources[split].add(row["source"])
        origin = origins[image_id]
        _require(all(origin[key] == row[key] for key in (
            "source", "license", "source_url", "group_id", "source_image_id",
        )) and origin["class_name"] == label and origin["sha256"] == row["hash"],
            f"Происхождение расходится с каталогом: {image_id}.")
        _require(row["source"] in evidence and evidence[row["source"]]["license"] == row["license"]
                 and evidence[row["source"]]["release_url"] == row["source_url"]
                 and evidence[row["source"]]["release"] == origin["source_version"],
                 f"Источник или лицензия расходятся с манифестом: {image_id}.")
        _require(evidence[row["source"]]["text"] in hashes
                 and evidence[row["source"]]["text"].startswith("licenses/")
                 and hashes[evidence[row["source"]]["text"]] == evidence[row["source"]]["text_sha256"],
                 "Отсутствует указанный текст лицензии или изменилась его контрольная сумма.")
        _require(SHA256.fullmatch(row["hash"]), f"Некорректный исходный SHA-256: {image_id}.")
        _require(owners.setdefault(("raw", row["hash"]), split) == split,
                 "Одинаковый исходный SHA-256 встречается в разных выборках.")
        _require(raw or not row["filepath"], "Каталог ссылается на отсутствующий оригинал.")
        _require(png or not (row["processed_filepath"] or row["processed_hash"]),
                 "Каталог ссылается на отсутствующий обработанный файл.")
        for enabled, variant, column, hash_column in (
            (raw, "originals", "filepath", "hash"), (png, "processed", "processed_filepath", "processed_hash"),
        ):
            if not enabled:
                continue
            path = row[column]
            suffix = Path(path).suffix
            extensions = (".png",) if variant == "processed" else (".jpg", ".jpeg", ".png")
            expected = image_member(layout, variant, label, split, image_id + suffix)
            _require(suffix in extensions and path == expected and path not in seen and
                     hashes.get(path) == row[hash_column], f"Путь или SHA-256 расходится: {path}.")
            _require(owners.setdefault((variant, row[hash_column]), split) == split,
                     "Одинаковые изображения встречаются в разных выборках.")
            seen.add(path)
        if png:
            item = processing[image_id]
            _require(all(item[key] == row[catalog_key] for key, catalog_key in (
                ("source_filepath", "filepath"), ("processed_filepath", "processed_filepath"),
                ("original_hash", "hash"), ("processed_hash", "processed_hash"),
            )) and item["processing_status"] == "processed" and
                json.loads(item["processing_parameters"]) == manifest["preprocessing"],
                f"Предварительная обработка расходится с каталогом: {image_id}.")
    _require(seen == {name for name in hashes if name.startswith(("originals/", "processed/"))},
             "В архиве есть изображения вне каталога.")
    _require(manifest["classes"] == dict(Counter(row["label"] for row in dataset.values()))
             and manifest["sources"] == dict(Counter(row["source"] for row in dataset.values()))
             and manifest["splits"] == {name: sum(values.values()) for name, values in per_split.items()}
             and manifest["split_classes"] == per_split and manifest["group_count"] == len(groups)
             and manifest["split_groups"] == {role: len(items) for role, items in split_groups.items()}
             and manifest["split_sources"] == {role: sorted(items) for role, items in split_sources.items()},
             "Распределения или число групп в манифесте не совпадают с каталогом.")


def verify_archive(path):
    """Проверить структуру, согласованность метаданных, CRC и SHA-256 каждого файла."""
    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
            names = {member.filename for member in members}
            folded = {name.casefold() for name in names}
            _require(len(folded) == len(members) and all(
                safe_member(member.filename) and member.orig_filename == member.filename
                and ((member.external_attr >> 16) & 0o170000) in (0, 0o100000)
                and all(parent.as_posix().casefold() not in folded for parent in PurePosixPath(member.filename).parents)
                for member in members
            ), "ZIP содержит повторяющиеся или небезопасные пути.")
            _require(REQUIRED <= names, "В архиве отсутствуют обязательные файлы.")
            manifest = json.loads(archive.read("manifest.json"))
            files = manifest["files"]
            _require(manifest["format_version"] == VERSION and len(members) == manifest["file_count"]
                     and len(files) == len(members) and set(files) == names
                     and manifest["class_to_index"] == CLASSES,
                     "Манифест не соответствует версии или списку файлов архива.")
            checksums = {}
            for line in archive.read("checksums.sha256").decode("utf-8").splitlines():
                digest, sep, name = line.partition("  ")
                _require(sep and SHA256.fullmatch(digest) and name not in checksums,
                         "Формат checksums.sha256 нарушен.")
                checksums[name] = digest
            _require(checksums.keys() == names - {"checksums.sha256"}, "Список SHA-256 неполный.")
            for name, digest in checksums.items():
                # Чтение каждой записи до EOF также проверяет её CRC средствами ZipFile.
                with archive.open(name) as stream:
                    _require(file_digest(stream, "sha256").hexdigest() == digest,
                             f"Не совпал SHA-256: {name}.")
            _check_catalog(archive, manifest, checksums)
            return manifest
    except VerificationError:
        raise
    except (BadZipFile, OSError, EOFError, ValueError, KeyError, TypeError, RuntimeError, DecompressionError) as error:
        raise VerificationError(f"Не удалось проверить ZIP: {error}") from error


def sha256_argument(value):
    digest = value.lower()
    if not SHA256.fullmatch(digest):
        raise argparse.ArgumentTypeError("укажите SHA-256 из 64 шестнадцатеричных символов")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Путь к ZIP")
    parser.add_argument("--sha256", type=sha256_argument, help="Ожидаемый SHA-256 файла ZIP (64 символа)")
    args = parser.parse_args()
    try:
        if args.sha256:
            with args.archive.open("rb") as stream:
                _require(file_digest(stream, "sha256").hexdigest() == args.sha256,
                         "Не совпал SHA-256 файла ZIP.")
        manifest = verify_archive(args.archive)
    except (OSError, VerificationError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Проверено изображений: {manifest['image_count']}, файлов: {manifest['file_count']}.")


if __name__ == "__main__":
    main()
