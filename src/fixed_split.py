"""Проверки источников и происхождения для фиксированного разделения."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

import config
from src.batch_import import rgb_hash
from src.dataset import Dataset, DatasetError, ImageRecord


DEFAULT_ROLES = (("CiF", "train"), ("METU", "validation"), ("Concrete400", "test"))
KNOWN_FAMILIES = {
    "cif": "cif",
    "cracks in the foundation": "cif",
    "metu": "metu",
    "metu segmentation": "metu",
    "concrete crack segmentation dataset": "metu",
    "concrete crack images for classification": "metu",
    "concrete400": "concrete400",
    # Conglomerate включает материал SDNET2018, поэтому держим их вместе.
    "sdnet2018": "sdnet2018-conglomerate",
    "concrete crack conglomerate dataset": "sdnet2018-conglomerate",
}
SHA256 = re.compile(r"[0-9a-f]{64}")


def source_key(value: str) -> str:
    return " ".join(value.split()).casefold()


@dataclass(frozen=True)
class FixedSettings:
    source_roles: tuple[tuple[str, str], ...] = DEFAULT_ROLES

    def normalized(self) -> dict[str, str]:
        roles = {}
        for name, role in self.source_roles:
            key = source_key(name)
            if not key or not name.isprintable() or role not in config.SPLIT_NAMES:
                raise DatasetError("Укажите название источника и допустимую выборку.")
            if key in roles:
                raise DatasetError(f"Источник указан несколько раз: {name}.")
            roles[key] = role
        return roles

    def validate(self) -> None:
        self.normalized()

    def to_dict(self) -> dict:
        return {"source_roles": self.normalized()}


@dataclass(frozen=True)
class SourceReview:
    assignments: dict[str, str]
    exclusions: dict[str, str]
    conflicts: dict[str, str]
    families: dict[str, str]
    overlaps: dict[str, list[str]]
    provenance_hashes: dict[str, tuple]
    audit: dict


def _read_origin(dataset: Dataset, record: ImageRecord) -> tuple[dict, str]:
    path = dataset.batch_provenance_path(record)
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return {}, ""
    try:
        origin = json.loads(content)
        fields = origin["fields"]
        if origin["schema_version"] != 1 or origin["image_id"] != record.image_id:
            raise ValueError
        if not isinstance(fields, dict) or any(not isinstance(value, str) for value in fields.values()):
            raise ValueError
        return fields, sha256(content).hexdigest()
    except (ValueError, KeyError, TypeError) as error:
        raise DatasetError("Некорректный JSON происхождения фотографии.") from error


def _audit(dataset: Dataset) -> tuple[set[str], list, str, str]:
    path = dataset.storage_path(dataset.metadata_csv.parent / "split_visual_audit.json")
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return set(), [], "", ""
    try:
        audit = json.loads(content)
        reviewed = audit["reviewed_sha256"]
        pairs = audit["confirmed_pairs"]
        if (audit["version"] != 1 or not isinstance(reviewed, list) or not isinstance(pairs, list)
                or any(not isinstance(pair, list) or len(pair) != 2 for pair in pairs)
                or any(not SHA256.fullmatch(value) for value in [*reviewed, *(x for p in pairs for x in p)])):
            raise ValueError
        note = audit.get("note", "")
        if not isinstance(note, str):
            raise ValueError
        return set(reviewed), pairs, sha256(content).hexdigest(), note
    except (ValueError, TypeError, KeyError) as error:
        raise DatasetError("Некорректный журнал визуального аудита split_visual_audit.json.") from error


def _validate_origin(record: ImageRecord, fields: dict, role: str) -> str:
    for field, current in (("group_id", record.group_id), ("class_name", record.label),
                           ("sha256", record.hash)):
        value = fields.get(field)
        if value is not None and field == "sha256":
            value = value.lower()
        if value is not None and value.strip() != current.strip():
            return f"Поле {field} в каталоге расходится с манифестом."
    proposed = fields.get("proposed_split", "").strip()
    if proposed and proposed != role:
        return f"Предполагаемая роль {proposed} конфликтует с назначением {role}."
    return ""


def _add(index, key, role, image_id) -> None:
    if key:
        index[key][role].append(image_id)


def _overlaps(index) -> dict:
    return {key: owners for key, owners in index.items() if len(owners) > 1}


def _audit_groups(pairs) -> dict[str, str]:
    parents = {}

    def root(value):
        while value in parents:
            value = parents[value]
        return value

    for left, right in pairs:
        first, second = sorted((root(left), root(right)))
        if first != second:
            parents[second] = first
    return {value: root(value) for pair in pairs for value in pair}


def review_sources(
    dataset: Dataset, records: list[ImageRecord], candidates: set[str], settings: FixedSettings,
) -> SourceReview:
    roles = settings.normalized()
    assignments, exclusions, conflicts, fingerprints = {}, {}, {}, {}
    families = {key: KNOWN_FAMILIES.get(key, key) for key in roles}
    family_sources = defaultdict(set)
    identity = {name: defaultdict(lambda: defaultdict(list)) for name in (
        "sources", "families", "source_frames", "rgb_hashes", "visual_links",
    )}
    try:
        reviewed, pairs, audit_hash, note = _audit(dataset)
    except (OSError, DatasetError) as error:
        conflicts[""] = str(error)
        reviewed, pairs, audit_hash, note = set(), [], "invalid", ""
    visual_groups = _audit_groups(pairs)
    for record in records:
        image_id = record.image_id
        key = source_key(record.source)
        try:
            fields, origin_hash = _read_origin(dataset, record)
        except (OSError, DatasetError) as error:
            fingerprints[image_id] = (record.source, record.source_url, record.license, "invalid")
            if image_id in candidates and key in roles:
                conflicts[image_id] = str(error)
            continue
        fingerprints[image_id] = (record.source, record.source_url, record.license, origin_hash)
        if image_id not in candidates:
            continue
        if fields and source_key(fields.get("source", "")) != key:
            conflicts[image_id] = "Источник в dataset.csv расходится со сведениями о происхождении."
            continue
        if key not in roles:
            exclusions[image_id] = "Для источника не назначена выборка."
            continue
        if not fields or not fields.get("source_image_id", "").strip():
            exclusions[image_id] = "Для фиксированного режима нужен ID кадра в JSON происхождения."
            continue
        role = roles[key]
        conflict = _validate_origin(record, fields, role)
        declared = source_key(fields.get("source_family", ""))
        family = KNOWN_FAMILIES.get(key, declared or key)
        if declared and key in KNOWN_FAMILIES and declared != family:
            conflict = "Семейство в происхождении расходится с известной связью источников."
        family_sources[key].add(family)
        families[key] = family
        if conflict:
            conflicts[image_id] = conflict
            continue
        try:
            payload = dataset.image_path(record).read_bytes()
            if sha256(payload).hexdigest() != record.hash:
                raise DatasetError("Исходный файл изменился во время проверки.")
            pixels, _ = rgb_hash(payload)
        except (OSError, ValueError, DatasetError) as error:
            conflicts[image_id] = f"Не удалось проверить пиксели оригинала: {error}"
            continue
        assignments[image_id] = role
        _add(identity["sources"], key, role, image_id)
        _add(identity["families"], family, role, image_id)
        _add(identity["rgb_hashes"], pixels, role, image_id)
        _add(identity["visual_links"], visual_groups.get(record.hash), role, image_id)
        frame = fields["source_image_id"].strip().casefold()
        _add(identity["source_frames"], f"id:{frame}", role, image_id)
        for name, namespace, current in (
            ("input_sha256", "file", record.hash), ("input_pixel_sha256", "rgb", pixels),
        ):
            _add(identity["source_frames"], f"{namespace}:{current}", role, image_id)
            digest = fields.get(name, "").strip().lower()
            if digest:
                if not SHA256.fullmatch(digest):
                    conflicts[image_id] = f"Некорректная контрольная сумма исходного кадра: {name}."
                _add(identity["source_frames"], f"{namespace}:{digest}", role, image_id)

    for key, members in family_sources.items():
        if len(members) > 1:
            conflicts[""] = f"Для источника «{key}» указано несколько семейств."
    for key, role in roles.items():
        _add(identity["families"], families[key], role, "")

    names = {"sources": "источник", "families": "семейство", "source_frames": "исходный кадр",
             "rgb_hashes": "точное совпадение RGB", "visual_links": "подтверждённая визуальная связь"}
    overlaps = {}
    for kind, index in identity.items():
        violations = _overlaps(index)
        overlaps[kind] = sorted(violations)
        for value, violation in violations.items():
            reason = f"Между выборками пересекается {names[kind]} «{value}»."
            for ids in violation.values():
                for image_id in ids:
                    conflicts[image_id] = reason
    selected = {r.hash for r in records if r.image_id in assignments}
    audit_report = {"sha256": audit_hash, "reviewed": len(selected & reviewed),
                    "total": len(selected), "confirmed_pairs": len(pairs), "note": note}
    return SourceReview(assignments, exclusions, conflicts, families, overlaps, fingerprints, audit_report)
