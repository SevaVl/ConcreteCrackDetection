"""Самостоятельная документация для выбранного варианта ZIP."""


def dataset_card(manifest):
    split = manifest["split_state"]
    preprocessing = manifest["preprocessing"]
    source_lines = "\n".join(f"| {source} | {count} |" for source, count in sorted(manifest["sources"].items()))
    split_lines = "\n".join(
        f"| {role} | {count} | {manifest['split_classes'][role].get('crack', 0)} | "
        f"{manifest['split_classes'][role].get('no_crack', 0)} | {manifest['split_groups'][role]} |"
        for role, count in manifest["splits"].items()
    )
    audit = split.get("visual_audit")
    if audit:
        audit_text = (
            f"В сохранённом визуальном аудите проверено {audit['reviewed']} из {audit['total']} изображений, "
            f"зафиксировано связей — {audit['confirmed_pairs']}. Для рабочего научного набора исследование включало "
            "хеши RGB, перцептивные хеши, сопоставление локальных признаков и ручную проверку подозрительных пар."
        )
    else:
        audit_text = "Манифест этого выпуска не содержит сохранённого визуального аудита."
    cohort = ""
    if manifest["splits"]["test"]:
        sources = manifest["split_sources"]["test"]
        groups = manifest["split_groups"]["test"]
        cohort = (f"Test содержит {manifest['splits']['test']} изображений. Число источников — {len(sources)}, "
                  f"число групп — {groups}. Источники Test — {', '.join(sources)}. ")
    if manifest["diagnostic"]:
        origin_text = "Изображения искусственно сгенерированы для проверки инструментов. Научные выводы по ним не делаются."
    else:
        origin_text = (
            "Рабочий набор собран из документированных научных релизов. Для класса `crack` отбирали бетон с видимой "
            "трещиной, для `no_crack` — участки без различимой трещины. Использовали исходные аннотации и маски, "
            "проверяли материал, однозначность класса, качество и различимость при размере входа модели. "
            "Проверяемое происхождение включает ID исходного кадра, координаты кропа и контрольные суммы. "
            "Критерии ручного отбора исключали мешающие признаки и учитывали баланс условий съёмки. "
            "Для CiF возможна зависимость от цвета поверхности и концентрация по конструкциям. "
            "Для переноса на новые конструкции требуется отдельная независимая оценка."
        )
    return f"""# Паспорт набора ConcreteCrackDetection

Набор предназначен для бинарной классификации изображений бетонных поверхностей. Класс `crack` обозначает видимую трещину, `no_crack` — отсутствие различимой трещины.

В архиве {manifest['image_count']} записей. Из них `crack` — {manifest['classes'].get('crack', 0)}, `no_crack` — {manifest['classes'].get('no_crack', 0)}. Когда экспортированы оба варианта, одна запись имеет два файла изображения.

| Источник | Изображений |
| --- | ---: |
{source_lines}

| Выборка | Изображений | crack | no_crack | Групп |
| --- | ---: | ---: | ---: | ---: |
{split_lines}

## Формирование и происхождение

{origin_text}

`originals/`, если присутствует, содержит импортированные файлы побайтно. В научном выпуске это в том числе отобранные кропы, а полные кадры и маски прослеживаются по `provenance.csv`. Преобразование для подготовленных копий применяется с коррекцией EXIF, переводом в {preprocessing['mode']}, масштабированием {preprocessing['resize']} до {preprocessing['image_size']} × {preprocessing['image_size']} с сохранением пропорций и цветом полей {preprocessing['padding']}. Минимальная сторона исходника — {preprocessing['min_side']} пикселей. Формат — {preprocessing['format']}. Экспорт копирует готовые файлы. Аугментация и нормализация при подготовке PNG не применяются.

## Группы, дубликаты и ограничения

Разделение проверено в режиме `{split['mode']}`. Всего {manifest['group_count']} групп. Группы консервативны и отражают сохранённые сведения о происхождении. Число независимых физических объектов съёмки неизвестно и не определяется числом групп. {cohort}При проверке использованы идентификаторы, группы и SHA-256 исходных и обработанных файлов. {audit_text} Отсутствие обнаруженных дубликатов не доказывает отсутствие всех визуальных пересечений.

Подходящие сценарии — воспроизведение классификации и сравнение моделей с фиксированными выборками. Для выбора модели и настроек используйте Train и Validation, Test оставляйте для итоговой оценки. Набор даёт бинарные метки для целых изображений. Для локализации, сегментации и инженерной оценки безопасности необходимы другие данные и критерии.

## Использование и лицензии

Сохраните назначения `split`, явно указывайте режим подготовки и проверяйте SHA-256 после переноса. Сведения об авторах, лицензиях отдельных источников и выполненных изменениях приведены в [атрибуции](licenses/ATTRIBUTION.md). Условия действуют по источникам. [Инструкция](README.md)
"""


def _pytorch_example(options):
    processed = options["processed"]
    variant = "processed" if processed else "originals"
    if options["layout"] == "split":
        return f"""```python
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor

dataset = ImageFolder(root / "{variant}" / "train", transform=ToTensor())
print(dataset.class_to_idx)  # {{"crack": 0, "no_crack": 1}}
project_indices = {{"no_crack": 0, "crack": 1}}
index_map = {{index: project_indices[name] for name, index in dataset.class_to_idx.items()}}
image, folder_target = dataset[0]
project_target = index_map[folder_target]
```

Для Validation и Test укажите каталог `validation` или `test`. `target_transform=index_map.__getitem__` можно передать в `ImageFolder`, чтобы преобразовывать цель при чтении. Индексы проекта и обученной модели остаются `no_crack=0`, `crack=1`.
"""
    if options["layout"] == "class":
        example = f'ImageFolder(root / "{variant}") прочтёт все выборки вместе. Для соблюдения разделения используйте фильтр CSV ниже.'
    else:
        example = "В плоской структуре классы и выборки задаются CSV. Используйте фильтр ниже."
    column = "processed_filepath" if processed else "filepath"
    return f"""{example}

```python
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

class ConcreteDataset(Dataset):
    def __init__(self, split):
        self.rows = catalog[catalog["split"] == split].reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(root / row["{column}"]) as source:
            image = to_tensor(source.convert("RGB"))
        return image, {{"no_crack": 0, "crack": 1}}[row["label"]]

dataset = ConcreteDataset("train")
```
"""


def archive_readme(manifest):
    options = manifest["options"]
    depth = {"split": "<выборка>/<класс>/", "class": "<класс>/", "flat": ""}[options["layout"]]
    structure = []
    if options["originals"]:
        structure.append(f"- `originals/{depth}` — импортированные файлы.")
    if options["processed"]:
        structure.append(f"- `processed/{depth}` — подготовленные PNG. `preprocessing.csv` описывает преобразования.")
    if options["reports"]:
        structure.append("- `reports/` — сводки разделения и предварительной обработки.")
    return f"""# ConcreteCrackDetection

Перед распаковкой запустите `python verify_export.py <архив.zip> --sha256 <SHA-256 ZIP>`. Скрипт можно взять рядом с проектом или извлечь отдельно из ZIP. SHA-256 ZIP указан в сопроводительном файле `.zip.sha256` или в истории экспорта. Проверка сверяет CRC, SHA-256, состав файлов и связи в CSV. Распакуйте проверенный архив в отдельную папку, например командой `python -m zipfile -e <архив.zip> dataset`. Пути внутри архива относительные.

## Состав

{chr(10).join(structure)}
- `dataset.csv` — идентификатор, исходное имя, метка, выборка, группы, источник и пути файлов в архиве. Пустое поле пути означает, что вариант изображения отсутствует в ZIP. `hash` сохраняет SHA-256 импортированного изображения для трассировки.
- `provenance.csv` — сведения об исходном кадре, аннотации, версии релиза, кропе и предыдущих преобразованиях. `file_name`, `input_file`, `annotation_file` и `source_filename` относятся к исследовательским материалам или релизу автора. Это справочные ссылки на происхождение, а не указание на файлы внутри ZIP. Локальные абсолютные пути заменены пометкой о недоступности.
- `manifest.json` — версия формата, параметры экспорта, статистика, подписи состояния разделения и хеши метаданных исходного проекта.
- `checksums.sha256` — SHA-256 всех файлов внутри ZIP, кроме самого списка.
- `DATASET_CARD.md`, `licenses/`, `verify_export.py` — паспорт, атрибуция, исходные тексты лицензий и независимый скрипт проверки.

## Чтение CSV и загрузка изображений

```python
from pathlib import Path
import pandas as pd

root = Path("dataset")
catalog = pd.read_csv(root / "dataset.csv", encoding="utf-8", keep_default_na=False)
train_rows = catalog[catalog["split"] == "train"]
print(train_rows[["image_id", "label", "source"]].head())
```

{_pytorch_example(options)}
Эти примеры читают изображения и метки. Для обучения задайте преобразования входа отдельно. При включённых оригиналах их размеры могут различаться. Сохраняйте `split` и `group_id` при переносе, не перераспределяйте фото между Train, Validation и Test.

Лицензии действуют по источникам. Сохраняйте [атрибуцию и тексты](licenses/ATTRIBUTION.md). [Паспорт набора и научные ограничения](DATASET_CARD.md)
"""
