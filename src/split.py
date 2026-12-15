"""Разделение набора данных по группам."""

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from random import Random
from uuid import uuid4

import config
from src.dataset import Dataset, DatasetError, ImageRecord, inspect_image
from src.fixed_split import FixedSettings, review_sources
from src.preprocessing import (
    Preprocessor,
    ProcessingRecord,
    processing_parameters,
)
from src.storage import atomic_output, write_csv

SPLITS = config.SPLIT_NAMES
CLASSES = tuple(config.CLASS_TO_INDEX)
REPORT_FILES = ("summary.json", "assignments.csv", "excluded.csv")
STATE_VERSION = 2


@dataclass(frozen=True)
class SplitSettings:
    percentages: tuple[float, float, float] = config.SPLIT_PERCENTAGES
    seed: int = config.RANDOM_SEED

    def validate(self) -> None:
        if len(self.percentages) != len(SPLITS) or any(
            type(value) not in (int, float) or not 0 < value <= 100
            for value in self.percentages
        ):
            raise DatasetError("Укажите три положительные доли выборок.")
        if sum(Decimal(str(value)) for value in self.percentages) != 100:
            raise DatasetError("Сумма долей должна быть равна 100%.")
        if type(self.seed) is not int or self.seed < 0:
            raise DatasetError("Seed должен быть целым числом от 0.")

    def to_dict(self) -> dict:
        return {
            "percentages": dict(zip(SPLITS, map(float, self.percentages))),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class SplitPhoto:
    record: ImageRecord
    raw_hash: str
    processed_hash: str
    processed_path: str
    processing: ProcessingRecord | None = None

    @property
    def group(self) -> str:
        return self.record.group_id.strip()


@dataclass(frozen=True)
class SplitIssue:
    image_id: str
    filename: str
    level: str
    reason: str


@dataclass(frozen=True)
class Readiness:
    photos: list[SplitPhoto]
    eligible: list[SplitPhoto]
    issues: list[SplitIssue]
    reasons: list[str]
    preprocessing_parameters: dict
    candidates: tuple[str, ...] = ()

    @property
    def counts(self) -> dict:
        return {
            "total": len(self.photos),
            "eligible": len(self.eligible),
            "excluded": len(self.photos) - len(self.eligible),
            "groups": len({photo.group for photo in self.eligible}),
            "without_group": sum(not photo.group for photo in self.photos),
            "classes": {
                label: sum(p.record.label == label for p in self.eligible)
                for label in CLASSES
            },
            "class_groups": {
                label: len({
                    photo.group for photo in self.eligible
                    if photo.record.label == label
                })
                for label in CLASSES
            },
        }


@dataclass(frozen=True)
class Independence:
    image_ids: list[str]
    groups: list[str]
    raw_hashes: list[str]
    processed_hashes: list[str]
    filepaths: list[str]
    missing_classes: dict[str, list[str]]
    invalid_ids: list[str]
    unassigned_ids: list[str]

    @property
    def valid(self) -> bool:
        return not any(asdict(self).values())


@dataclass(frozen=True)
class SplitStatus:
    code: str
    reasons: list[str]
    settings: SplitSettings | FixedSettings
    independence: Independence | None = None
    summary: dict | None = None
    source_checks: dict | None = None


@dataclass(frozen=True)
class SplitInspection:
    readiness: Readiness
    assignments: dict[str, str]
    status: SplitStatus
    automatic_readiness: Readiness | None = None
    preview_token: str = ""


def _issue(record: ImageRecord, level: str, reason: str) -> SplitIssue:
    return SplitIssue(record.image_id, record.filename, level, reason)


def _duplicates(photos: Sequence[SplitPhoto]) -> list[list[SplitPhoto]]:
    # Связываем совпадения по оригиналу и PNG в общие цепочки.
    parents = list(range(len(photos)))

    def root(index: int) -> int:
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for key in ("raw_hash", "processed_hash"):
        seen = {}
        for index, photo in enumerate(photos):
            digest = getattr(photo, key)
            if digest:
                first = seen.setdefault(digest, index)
                parents[root(index)] = root(first)
    components = defaultdict(list)
    for index, photo in enumerate(photos):
        components[root(index)].append(photo)
    return [group for group in components.values() if len(group) > 1]


def _group_valid(value: str) -> bool:
    return bool(value) and value.isprintable()


def feasibility(photos: Sequence[SplitPhoto]) -> list[str]:
    if not photos:
        return ["Нет пригодных фотографий. Проверьте причины исключения."]
    reasons = []
    minimum = len(SPLITS)
    if len({photo.group for photo in photos}) < minimum:
        reasons.append("Нужны как минимум три разные пригодные группы.")
    for label in CLASSES:
        groups = {p.group for p in photos if p.record.label == label}
        if not groups:
            reasons.append(f"Среди пригодных фото отсутствует класс {label}.")
        elif len(groups) < minimum:
            reasons.append(
                f"Класс {label} есть только в {len(groups)} группах. "
                "Для трёх независимых выборок нужны три группы с этим классом."
            )
    return reasons


def _apply_duplicate_rules(
    photos: list[SplitPhoto], eligible: set[str], issues: list[SplitIssue],
) -> None:
    for group in _duplicates(photos):
        labels = {p.record.label for p in group if p.record.label in CLASSES}
        groups = {p.group for p in group if _group_valid(p.group)}
        if len(labels) > 1 or len(groups) > 1:
            names = ", ".join(p.record.filename for p in group)
            differences = []
            if len(labels) > 1:
                differences.append("разные классы")
            if len(groups) > 1:
                differences.append("разные группы")
            details = " и ".join(differences)
            reason = f"Конфликт точных дубликатов ({details}): {names}."
            for photo in group:
                eligible.discard(photo.record.image_id)
                issues.append(_issue(photo.record, "conflict", reason))
            continue
        candidates = (p for p in group if p.record.image_id in eligible)
        keeper = next(candidates, group[0])
        for photo in group:
            if photo is not keeper:
                eligible.discard(photo.record.image_id)
                reason = f"Точный дубликат снимка «{keeper.record.filename}»."
                issues.append(_issue(photo.record, "exclusion", reason))


def validate_splits(
    photos: Sequence[SplitPhoto], assignments: Iterable[tuple[str, str]],
    *, eligible_ids: set[str] | None = None,
) -> Independence:
    by_id = {p.record.image_id: p for p in photos}
    allowed = set(by_id) if eligible_ids is None else eligible_ids
    assigned = Counter()
    groups = defaultdict(set)
    raw_hashes = defaultdict(set)
    processed_hashes = defaultdict(set)
    paths = defaultdict(set)
    labels = defaultdict(set)
    invalid = set()
    for image_id, split in assignments:
        assigned[image_id] += 1
        photo = by_id.get(image_id)
        if photo is None or split not in SPLITS:
            invalid.add(image_id)
            continue
        if image_id not in allowed or not (
            _group_valid(photo.group) and photo.raw_hash
            and photo.processed_hash and photo.processed_path
            and photo.record.label in CLASSES
        ):
            invalid.add(image_id)
        labels[split].add(photo.record.label)
        for value, ownership in (
            (photo.group, groups), (photo.raw_hash, raw_hashes),
            (photo.processed_hash, processed_hashes),
            (photo.record.filepath, paths), (photo.processed_path, paths),
        ):
            if value:
                ownership[value].add(split)

    def overlaps(ownership: dict) -> list[str]:
        repeated = (
            key for key, owners in ownership.items() if len(owners) > 1
        )
        return sorted(repeated)

    missing = {
        split: sorted(set(CLASSES) - labels[split]) for split in SPLITS
    }
    return Independence(
        sorted(image_id for image_id, count in assigned.items() if count > 1),
        overlaps(groups), overlaps(raw_hashes), overlaps(processed_hashes),
        overlaps(paths),
        {split: absent for split, absent in missing.items() if absent},
        sorted(invalid), sorted(allowed - assigned.keys()),
    )


def split_statistics(
    photos: Sequence[SplitPhoto], assignments: Mapping[str, str],
) -> dict:
    by_split = defaultdict(list)
    for photo in photos:
        split = assignments.get(photo.record.image_id)
        if split in SPLITS:
            by_split[split].append(photo)
    total = sum(map(len, by_split.values()))
    stats = {}
    for split in SPLITS:
        subset = by_split[split]
        size = len(subset)
        classes = {
            label: sum(p.record.label == label for p in subset)
            for label in CLASSES
        }
        stats[split] = {
            "photos": size,
            "percent": size * 100 / total if total else 0.0,
            "groups": len({p.group for p in subset if p.group}),
            "classes": classes,
            "class_percent": {
                label: count * 100 / size if size else 0.0
                for label, count in classes.items()
            },
        }
    return stats


def stratified_group_split(
    photos: Sequence[SplitPhoto], settings: SplitSettings = SplitSettings(),
) -> dict[str, str]:
    settings.validate()
    reasons = feasibility(photos)
    if reasons:
        raise DatasetError(" ".join(reasons))
    group_counts = defaultdict(Counter)
    for photo in photos:
        group_counts[photo.group][photo.record.label] += 1
    groups = sorted(group_counts)
    vectors = {
        group: tuple(group_counts[group][label] for label in CLASSES)
        for group in groups
    }
    totals = [sum(counts[i] for counts in vectors.values()) for i in range(2)]
    total = sum(totals)
    targets = [total * share / 100 for share in settings.percentages]
    rng = Random(settings.seed)
    best = None
    best_cost = None

    def cost(sizes: list[list[int]]) -> tuple[int, float, int]:
        class_errors = [abs(a * totals[1] - b * totals[0]) for a, b in sizes]
        # Половина снимка соответствует округлению ожидаемого числа класса.
        balance = sum(max(0, 2 * value - total) for value in class_errors)
        deviation = sum(
            abs(sum(row) - target) for row, target in zip(sizes, targets)
        )
        return balance, deviation, sum(class_errors)

    for attempt in range(32):
        order = groups.copy()
        rng.shuffle(order)
        partition_order = sorted(
            range(len(SPLITS)), key=targets.__getitem__, reverse=True,
        )
        if attempt:
            rng.shuffle(partition_order)
        mixed = [group for group in order if all(vectors[group])]
        singles = [
            [
                group for group in order
                if vectors[group][i] and not vectors[group][1 - i]
            ]
            for i in range(2)
        ]
        placed = {}
        sizes = [[0, 0] for _ in SPLITS]

        def adjust(group: str, index: int, sign: int) -> None:
            for i, count in enumerate(vectors[group]):
                sizes[index][i] += sign * count

        for index in partition_order:
            # Хватает одной смешанной группы или двух одноклассовых.
            if mixed:
                anchors = [mixed.pop()]
            else:
                anchors = [bucket.pop() for bucket in singles]
            for group in anchors:
                placed[group] = index
                adjust(group, index, 1)
        remaining = [group for group in order if group not in placed]
        remaining.sort(key=lambda group: sum(vectors[group]), reverse=True)
        for group in remaining:
            alternatives = []
            for index in partition_order:
                adjust(group, index, 1)
                alternatives.append((cost(sizes), index))
                adjust(group, index, -1)
            _, selected = min(alternatives)
            placed[group] = selected
            adjust(group, selected, 1)

        # Перенос целой группы допустим, только если оба класса остаются.
        for _ in range(2):
            for group in order:
                start = placed[group]
                current_cost = cost(sizes)
                adjust(group, start, -1)
                end = start
                if all(sizes[start]):
                    for index in partition_order:
                        if index == start:
                            continue
                        adjust(group, index, 1)
                        candidate = cost(sizes)
                        adjust(group, index, -1)
                        if candidate < current_cost:
                            current_cost, end = candidate, index
                placed[group] = end
                adjust(group, end, 1)

        candidate = cost(sizes)
        if best_cost is None or candidate < best_cost:
            best, best_cost = placed, candidate

    return {
        photo.record.image_id: SPLITS[best[photo.group]]
        for photo in sorted(photos, key=lambda item: item.record.image_id)
    }


def _digest(value) -> str:
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return sha256(data.encode("utf-8")).hexdigest()


FINGERPRINT_REASONS = {
    "membership": "Изменился состав датасета.",
    "labels": "Изменилась разметка фотографий.",
    "groups": "Изменились группы фотографий.",
    "originals": "Изменились исходные файлы или их контрольные суммы.",
    "processed": "Изменились обработанные PNG.",
    "preprocessing": "Изменились данные предварительной обработки.",
}

FIXED_FINGERPRINT_REASONS = {
    "source_provenance": "Изменились источники или сведения о происхождении фотографий.",
    "source_families": "Изменились семейства источников.",
    "visual_audit": "Изменились результаты визуального аудита.",
}


def _fingerprints(readiness: Readiness) -> dict[str, str]:
    photos = sorted(readiness.photos, key=lambda photo: photo.record.image_id)
    ids = [p.record.image_id for p in photos]
    return {
        "membership": _digest(ids),
        "labels": _digest([p.record.label for p in photos]),
        "groups": _digest([p.group for p in photos]),
        "originals": _digest([
            (p.record.filepath, p.record.hash, p.raw_hash) for p in photos
        ]),
        "processed": _digest([
            (p.processed_path, p.processed_hash) for p in photos
        ]),
        "preprocessing": _digest([
            readiness.preprocessing_parameters,
            [
                None if p.processing is None else (
                    p.processing.source_filepath,
                    p.processing.processed_filepath,
                    p.processing.processing_status,
                    p.processing.original_hash,
                    p.processing.processed_hash,
                    p.processing.processing_parameters,
                    p.processing.processed_width,
                    p.processing.processed_height,
                )
                for p in photos
            ],
        ]),
    }


def _json_write(path: Path, value: dict) -> None:
    with atomic_output(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def _existing_assignments(records: Sequence[ImageRecord]) -> dict[str, str]:
    return {r.image_id: r.split for r in records if r.split}


class DatasetSplitter:
    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        self.preprocessor = Preprocessor(dataset)
        state_path = config.SPLIT_STATE.relative_to(config.PROJECT_ROOT)
        reports_path = config.REPORTS_DIR.relative_to(config.PROJECT_ROOT)
        self.state_file = dataset.root / state_path
        self.reports = dataset.root / reports_path / "split"

    def _readiness(self, records: Sequence[ImageRecord]) -> Readiness:
        records = sorted(records, key=lambda record: record.image_id)
        manifest = self.preprocessor.read_manifest()
        min_side = self.preprocessor.saved_min_side(manifest)
        params = processing_parameters(min_side)
        params_json = json.dumps(params, sort_keys=True)
        checks = self.preprocessor.audit_records(records, min_side)
        photos = []
        issues = []
        eligible_ids = set()
        for check in checks:
            record = check.record
            saved = manifest.get(record.image_id)
            exclusions = [
                issue.message for issue in check.issues
                if issue.excludes and issue.code != "duplicate"
            ]
            group_id = record.group_id.strip()
            if not _group_valid(group_id):
                exclusions.append("Отсутствует или некорректен group_id.")
            for issue in check.issues:
                if issue.code in {"missing_license", "missing_source"}:
                    warning = issue.message + (
                        " Право на распространение не подтверждено."
                    )
                    issues.append(_issue(record, "warning", warning))

            png_hash = ""
            relative_png = ""
            try:
                png = self.dataset.processed_path(record)
                content = png.read_bytes()
                png_hash = sha256(content).hexdigest()
                relative_png = png.relative_to(self.dataset.root).as_posix()
            except FileNotFoundError:
                if saved and saved.processing_status == "processed":
                    exclusions.append("Обработанный PNG отсутствует.")
            except (OSError, DatasetError):
                exclusions.append("Обработанный PNG недоступен.")

            if saved is None or saved.processing_status != "processed":
                exclusions.append("Нет успешной предварительной обработки.")
            elif png_hash:
                if not self.preprocessor.matches_processing(
                    record, saved, params_json, check.digest, png_hash,
                ):
                    if record.label in CLASSES:
                        exclusions.append(
                            "Обработанная копия устарела или изменилась."
                        )
                elif not exclusions:
                    try:
                        size = inspect_image(content, "PNG")
                        if size != (config.IMAGE_SIZE, config.IMAGE_SIZE):
                            exclusions.append("Некорректные размеры PNG.")
                    except DatasetError:
                        exclusions.append("PNG повреждён или формат неверен.")

            photo = SplitPhoto(
                record, check.digest, png_hash, relative_png, saved,
            )
            photos.append(photo)
            if record.label in CLASSES and not exclusions:
                eligible_ids.add(record.image_id)
            for reason in exclusions:
                issues.append(_issue(record, "exclusion", reason))

        candidates = tuple(sorted(eligible_ids))
        _apply_duplicate_rules(photos, eligible_ids, issues)
        eligible = [p for p in photos if p.record.image_id in eligible_ids]
        reasons = feasibility(eligible)
        if any(issue.level == "conflict" for issue in issues):
            reasons.insert(0, "Устраните конфликты точных дубликатов.")
        return Readiness(photos, eligible, issues, reasons, params, candidates)

    def _fixed(self, base: Readiness, settings: FixedSettings) -> tuple[SplitInspection, dict]:
        candidate_ids = set(base.candidates)
        raw_hashes = {p.raw_hash for p in base.photos if p.record.image_id in candidate_ids}
        # Этап обработки может исключить вторую копию раньше разделения.
        duplicate_ids = {
            p.record.image_id for p in base.photos
            if p.raw_hash and p.raw_hash in raw_hashes and p.record.label in CLASSES
            and _group_valid(p.group)
        }
        review = review_sources(
            self.dataset, [p.record for p in base.photos], candidate_ids | duplicate_ids, settings,
        )
        # Проверяем связи и до устранения повторов, чтобы не скрыть пересечение.
        complete = validate_splits(
            base.photos, review.assignments.items(), eligible_ids=set(review.assignments),
        )
        issues = list(base.issues)
        conflicts = dict(review.conflicts)
        for photo in base.photos:
            image_id = photo.record.image_id
            if image_id in review.assignments and (
                photo.raw_hash in complete.raw_hashes or photo.processed_hash in complete.processed_hashes
            ):
                conflicts[image_id] = "Точный дубликат по SHA-256 между выборками."
            if image_id in review.assignments and photo.group in complete.groups:
                conflicts.setdefault(image_id, "Один group_id попадает в разные выборки.")
            if image_id in review.exclusions:
                issues.append(_issue(photo.record, "exclusion", review.exclusions[image_id]))
            if image_id in conflicts:
                issues.append(_issue(photo.record, "conflict", conflicts[image_id]))
        if "" in conflicts:
            issues.append(SplitIssue("", "", "conflict", conflicts[""]))
        if review.audit["reviewed"] < review.audit["total"]:
            issues.append(SplitIssue(
                "", "", "warning", "Визуальный аудит подтверждён только для части снимков.",
            ))
        eligible = [p for p in base.eligible if p.record.image_id in review.assignments]
        assignments = {p.record.image_id: review.assignments[p.record.image_id] for p in eligible}
        independence = validate_splits(eligible, assignments.items())
        reasons = []
        if conflicts or any(issue.level == "conflict" for issue in issues):
            reasons.append("Устраните конфликты, перечисленные в таблице исключений.")
        for role, labels in independence.missing_classes.items():
            reasons.append(f"В выборке {role} отсутствуют классы: {', '.join(labels)}.")
        readiness = replace(base, eligible=eligible, reasons=reasons, issues=issues)
        checks = {
            **review.overlaps, "audit": review.audit, "source_families": review.families,
            "raw_hashes": complete.raw_hashes, "processed_hashes": complete.processed_hashes,
            "groups": complete.groups,
        }
        details = {
            "source_provenance": _digest(review.provenance_hashes),
            "source_families": _digest(review.families),
            "visual_audit": review.audit["sha256"],
        }
        fingerprints = {**_fingerprints(readiness), **details}
        status = SplitStatus("preview", reasons, settings, independence, source_checks=checks)
        return SplitInspection(readiness, assignments, status, base), fingerprints

    def _load_state(self) -> tuple[dict, SplitSettings | FixedSettings]:
        path = self.dataset.storage_path(self.state_file)
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            version = state["version"]
            if version not in (1, STATE_VERSION):
                raise ValueError("неподдерживаемая версия")
            mode = "automatic" if version == 1 else state["mode"]
            expected = set(FINGERPRINT_REASONS)
            if mode == "fixed_sources":
                settings = FixedSettings(tuple(state["settings"]["source_roles"].items()))
                expected.update(FIXED_FINGERPRINT_REASONS)
            elif mode == "automatic":
                settings = SplitSettings(
                    tuple(state["settings"]["percentages"][name] for name in SPLITS),
                    state["settings"]["seed"],
                )
            else:
                raise ValueError("неизвестный режим разделения")
            settings.validate()
            if version == STATE_VERSION and state["settings_fingerprint"] != _digest(settings.to_dict()):
                raise ValueError("контрольная сумма настроек не совпадает")
            fingerprints = state["fingerprints"]
            if set(fingerprints) != expected or (
                state["dataset_fingerprint"] != _digest(fingerprints)
            ):
                raise ValueError("некорректный отпечаток")
            required = (
                "assignment_fingerprint", "report_folder", "created_at",
            )
            for key in required:
                if not isinstance(state[key], str) or not state[key]:
                    raise ValueError("неполные сведения о разделении")
            return state, settings
        except FileNotFoundError as error:
            message = "Отсутствует сохранённый отпечаток разделения."
            raise DatasetError(message) from error
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            message = f"Не удалось прочитать split_state.json: {error}"
            raise DatasetError(message) from error

    def _inspect_saved(
        self, readiness: Readiness, assignments: dict[str, str],
        desired: SplitSettings | FixedSettings | None,
    ) -> SplitInspection:
        has_state = self.dataset.storage_path(self.state_file).exists()
        if not assignments and not has_state:
            status = SplitStatus("not_run", [], desired or SplitSettings())
            return SplitInspection(readiness, assignments, status)
        try:
            state, settings = self._load_state()
        except DatasetError as error:
            status = SplitStatus(
                "invalid", [str(error)], desired or SplitSettings(),
            )
            return SplitInspection(readiness, assignments, status)

        base = readiness
        source_checks = None
        reasons_by_key = FINGERPRINT_REASONS
        if isinstance(settings, FixedSettings):
            plan, fingerprints = self._fixed(readiness, settings)
            readiness = plan.readiness
            source_checks = plan.status.source_checks
            reasons_by_key = {**FINGERPRINT_REASONS, **FIXED_FINGERPRINT_REASONS}
        else:
            fingerprints = _fingerprints(readiness)
        eligible_ids = {p.record.image_id for p in readiness.eligible}
        independence = validate_splits(
            readiness.photos, assignments.items(), eligible_ids=eligible_ids,
        )
        # При добавлении или удалении достаточно указать изменение состава.
        if fingerprints["membership"] != state["fingerprints"]["membership"]:
            reasons = [FINGERPRINT_REASONS["membership"]]
        else:
            reasons = [
                reason for key, reason in reasons_by_key.items()
                if fingerprints[key] != state["fingerprints"][key]
            ]
        if desired is not None:
            desired.validate()
            if type(desired) is not type(settings) or desired.to_dict() != settings.to_dict():
                reasons.append("Изменились параметры разделения, режим или seed.")
        if any(value not in SPLITS for value in assignments.values()):
            code, reasons = "invalid", ["В dataset.csv неизвестное значение split."]
        elif reasons:
            code = "stale"
        else:
            if state["assignment_fingerprint"] != _digest(assignments):
                reasons.append("Назначения в dataset.csv изменились после записи.")
            if not independence.valid or readiness.reasons:
                reasons.append("Выборки не прошли проверку независимости.")
            if isinstance(settings, FixedSettings) and assignments != plan.assignments:
                reasons.append("Фактические выборки расходятся с назначениями источников.")
            code = "invalid" if reasons else "current"
        status = SplitStatus(code, reasons, settings, independence, state, source_checks)
        return SplitInspection(readiness, assignments, status, base)

    def inspect(
        self, settings: SplitSettings | FixedSettings | None = None,
    ) -> SplitInspection:
        with self.dataset.locked_images() as records:
            readiness = self._readiness(records)
            assignments = _existing_assignments(records)
            return self._inspect_saved(readiness, assignments, settings)

    def require_current(
        self, settings: SplitSettings | FixedSettings | None = None,
    ) -> dict[str, str]:
        """Вернуть актуальные проверенные назначения из dataset.csv."""
        return self.require_current_inspection(settings).assignments

    def require_current_inspection(
        self, settings: SplitSettings | FixedSettings | None = None,
    ) -> SplitInspection:
        """Вернуть один проверенный снимок назначений и исходных записей."""
        inspection = self.inspect(settings)
        if inspection.status.code != "current":
            details = " ".join(inspection.status.reasons)
            message = "Для использования нужно актуальное разделение. "
            message += details
            raise DatasetError(message.strip())
        return inspection

    def _report(
        self, folder: Path, state: dict, readiness: Readiness,
        assignments: Mapping[str, str],
    ) -> None:
        write_csv(
            folder / "assignments.csv",
            (
                "image_id", "filename", "label", "group_id", "source", "split",
                "raw_filepath", "processed_filepath", "raw_hash",
                "processed_hash",
            ),
            (
                {
                    "image_id": p.record.image_id,
                    "filename": p.record.filename,
                    "label": p.record.label, "group_id": p.group,
                    "source": p.record.source,
                    "split": assignments[p.record.image_id],
                    "raw_filepath": p.record.filepath,
                    "processed_filepath": p.processed_path,
                    "raw_hash": p.raw_hash, "processed_hash": p.processed_hash,
                }
                for p in readiness.eligible
            ),
        )
        write_csv(
            folder / "excluded.csv",
            ("image_id", "filename", "level", "reason"),
            (
                asdict(issue) for issue in readiness.issues
                if issue.level != "warning"
            ),
        )
        statistics = split_statistics(readiness.eligible, assignments)
        targets = state["settings"].get("percentages", dict(zip(SPLITS, config.SPLIT_PERCENTAGES)))
        _json_write(folder / "summary.json", {
            **state,
            "readiness": readiness.counts,
            "statistics": statistics,
            "difference_from_target_pp": {
                role: round(statistics[role]["percent"] - targets[role], 2) for role in SPLITS
            },
            "warnings": [
                asdict(issue) for issue in readiness.issues
                if issue.level == "warning"
            ],
        })

    def _save(
        self, records: list[ImageRecord], readiness: Readiness,
        settings: SplitSettings | FixedSettings, assignments: dict[str, str],
        independence: Independence,
        *, fingerprints: dict | None = None, source_checks: dict | None = None,
    ) -> dict:
        date = datetime.now(UTC)
        folder_name = f"{date:%Y%m%dT%H%M%SZ}-{uuid4().hex}"
        folder = self.dataset.storage_path(self.reports / folder_name)
        state_path = self.dataset.storage_path(self.state_file)
        if fingerprints is None:
            fingerprints = _fingerprints(readiness)
        state = {
            "version": STATE_VERSION,
            "mode": "fixed_sources" if isinstance(settings, FixedSettings) else "automatic",
            "created_at": date.isoformat(timespec="seconds"),
            "settings": settings.to_dict(),
            "settings_fingerprint": _digest(settings.to_dict()),
            "dataset_fingerprint": _digest(fingerprints),
            "fingerprints": fingerprints,
            "assignment_fingerprint": _digest(assignments),
            "independence": {
                "valid": independence.valid, **asdict(independence),
            },
            "report_folder": folder.relative_to(self.dataset.root).as_posix(),
        }
        if source_checks is not None:
            state["source_checks"] = source_checks
        created_folder = updated_state = False
        try:
            previous = state_path.read_bytes() if state_path.exists() else None
            folder.mkdir(parents=True, exist_ok=False)
            created_folder = True
            self._report(folder, state, readiness, assignments)
            _json_write(state_path, state)
            updated_state = True
            # CSV заменяется последним, сразу для всех строк.
            self.dataset.save_splits(records, assignments)
        except (OSError, ValueError, csv.Error, DatasetError) as error:
            problems = []
            if updated_state:
                try:
                    if previous is None:
                        state_path.unlink(missing_ok=True)
                    else:
                        with atomic_output(state_path, binary=True) as stream:
                            stream.write(previous)
                except OSError:
                    problems.append("Не восстановлен прежний отпечаток.")
            if created_folder:
                try:
                    for name in REPORT_FILES:
                        (folder / name).unlink(missing_ok=True)
                    folder.rmdir()
                except OSError:
                    problems.append("Не удалось удалить незавершённый отчёт.")
            message = f"Не удалось сохранить разделение: {error}"
            raise DatasetError(" ".join([message, *problems])) from error
        return state

    def _plan_fixed(self, records, settings: FixedSettings) -> tuple[SplitInspection, dict]:
        plan, fingerprints = self._fixed(self._readiness(records), settings)
        state = self.dataset.storage_path(self.state_file)
        token = _digest({
            "dataset": str(self.dataset.root), "fingerprints": fingerprints,
            "settings": settings.to_dict(), "proposed": plan.assignments,
            "existing": _existing_assignments(records),
            "state": sha256(state.read_bytes()).hexdigest() if state.exists() else "",
        })
        return replace(plan, preview_token=token), fingerprints

    def preview_fixed(self, settings: FixedSettings = FixedSettings()) -> SplitInspection:
        settings.validate()
        with self.dataset.locked_images() as records:
            return self._plan_fixed(records, settings)[0]

    def run(
        self, settings: SplitSettings | FixedSettings = SplitSettings(),
        *, replace_existing: bool = False,
        confirmed: bool = False, preview_token: str = "",
    ) -> SplitInspection:
        settings.validate()
        with self.dataset.locked_images() as records:
            has_state = self.dataset.storage_path(self.state_file).exists()
            existing = has_state or bool(_existing_assignments(records))
            if existing and not replace_existing:
                raise DatasetError("Подтвердите замену разделения.")
            if isinstance(settings, FixedSettings):
                if confirmed is not True or not preview_token:
                    raise DatasetError("Рассчитайте и подтвердите фиксированное разделение.")
                plan, fingerprints = self._plan_fixed(records, settings)
                if plan.preview_token != preview_token:
                    raise DatasetError("Входные данные или настройки изменились. Повторите расчёт.")
                if plan.readiness.reasons or not plan.status.independence.valid:
                    raise DatasetError(" ".join(plan.readiness.reasons) or "Нарушена независимость выборок.")
                state = self._save(
                    records, plan.readiness, settings, plan.assignments, plan.status.independence,
                    fingerprints=fingerprints, source_checks=plan.status.source_checks,
                )
                return replace(plan, status=SplitStatus(
                    "current", [], settings, plan.status.independence, state, plan.status.source_checks,
                ))
            readiness = self._readiness(records)
            if readiness.reasons:
                raise DatasetError(" ".join(readiness.reasons))
            assignments = stratified_group_split(readiness.eligible, settings)
            independence = validate_splits(
                readiness.eligible, assignments.items(),
            )
            if not independence.valid:
                raise DatasetError("Выборки не прошли проверку независимости.")
            state = self._save(
                records, readiness, settings, assignments, independence,
            )
            status = SplitStatus("current", [], settings, independence, state)
            return SplitInspection(readiness, assignments, status)

    def reset(self, *, confirmed: bool = False) -> None:
        if not confirmed:
            raise DatasetError("Подтвердите сброс разделения.")
        with self.dataset.locked_images() as records:
            state = self.dataset.storage_path(self.state_file)
            moved = False
            backup = state.with_name(f".split-reset-{uuid4().hex}.tmp")
            try:
                if state.exists():
                    state.rename(backup)
                    moved = True
                if _existing_assignments(records):
                    self.dataset.save_splits(records, {})
            except (OSError, DatasetError) as error:
                if moved:
                    try:
                        backup.rename(state)
                    except OSError as recover_error:
                        raise DatasetError(
                            "Сброс не выполнен. "
                            f"Отпечаток остался в {backup.name}."
                        ) from recover_error
                raise DatasetError(f"Сброс не выполнен: {error}") from error
            if moved:
                try:
                    backup.unlink()
                except OSError as error:
                    raise DatasetError(
                        f"Разделение сброшено. Остался файл {backup.name}."
                    ) from error
