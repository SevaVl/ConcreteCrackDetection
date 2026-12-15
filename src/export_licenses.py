"""Подтверждённые условия распространения конкретных научных релизов."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from src.dataset import DatasetError

LICENSE_DIRECTORY = Path(__file__).resolve().parents[1] / "licenses"
CDLA_TEXT = "4531a67d443284d93ffed0803df5b10634aff21c3d77e381f2d48af01d875868"
CC_TEXT = "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"
CIF_VERSION = "758cdc9295456971027ee44553c2db013a60993b"


@dataclass(frozen=True)
class ReleaseLicense:
    source: str
    title: str
    authors: str
    version: str
    release_url: str
    evidence_url: str
    license: str
    license_url: str
    text_sha256: str
    changes: str
    acquisition_prefix: str = ""

    @property
    def text_path(self) -> str:
        return f"licenses/{self.license}.txt"

    def text(self, directory: Path) -> bytes:
        try:
            data = (directory / f"{self.license}.txt").read_bytes()
        except OSError as error:
            raise DatasetError(f"Не найден текст лицензии {self.license}. Восстановите файл проекта.") from error
        if sha256(data).hexdigest() != self.text_sha256:
            raise DatasetError(f"Текст лицензии {self.license} отличается от подтверждённого.")
        data.decode("utf-8")
        return data

    def as_manifest(self) -> dict:
        return {
            "source": self.source, "title": self.title, "authors": self.authors, "release": self.version,
            "release_url": self.release_url, "evidence_url": self.evidence_url, "license": self.license,
            "license_url": self.license_url, "text": self.text_path, "text_sha256": self.text_sha256,
        }


RELEASES = {
    entry.source: entry for entry in (
        ReleaseLicense(
            "CiF", "Cracks in the Foundation: A Civil Infrastructure Dataset to Challenge Vision Foundation Models",
            "Nicola Farronato, Niccolò Avogaro, Thomas Frick, Mattia Rigotti, Rizwan Ullah Khan, Michele Magno, "
            "Konrad Schindler, Cristiano Malossi, Florian Scheidegger (2026)",
            CIF_VERSION, f"https://huggingface.co/datasets/ibm-research/cif-dataset/tree/{CIF_VERSION}",
            "https://github.com/IBM/cracks-in-the-foundation-dataset#license",
            "CDLA-Permissive-2.0", "https://cdla.dev/permissive-2-0/", CDLA_TEXT,
            "Отобраны участки плиток бетонных поверхностей, выделены кропы и присвоены бинарные метки. "
            "Публикация авторов: https://arxiv.org/abs/2605.18413.",
            "https://huggingface.co/datasets/ibm-research/cif-dataset/",
        ),
        ReleaseLicense(
            "METU", "Concrete Crack Segmentation Dataset", "Çağlar Fırat Özgenel (2019)",
            "V1, Mendeley Data", "https://doi.org/10.17632/jwsn7tfbrp.1",
            "https://data.mendeley.com/datasets/jwsn7tfbrp/1",
            "CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/", CC_TEXT,
            "Из фотографий версии с масками выделены кропы и присвоены бинарные метки. "
            "Использован выпуск сегментации, DOI 10.17632/jwsn7tfbrp.1.",
            "https://data.mendeley.com/datasets/jwsn7tfbrp/1",
        ),
        ReleaseLicense(
            "Concrete400", "Concrete400: A Multi-Task Pixel-Level Crack Dataset from Urban Infrastructure in Vietnam",
            "Le Hoai Nam, Nguyen Ngoc Lan, Vu Manh Trung, Nguyen Nam Son, Vu Quang Tuyen, Tran Ngoc Hoa (2026)",
            "v1, Zenodo 21193945", "https://doi.org/10.5281/zenodo.21193945",
            "https://www.sciencedirect.com/science/article/pii/S2352340926007936",
            "CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/", CC_TEXT,
            "Из пар раздела Segmentation выделены кропы и присвоены бинарные метки. Исходный выпуск и условия "
            "CC BY 4.0 указаны в README авторов. DOI 10.5281/zenodo.21193945.",
            "https://zenodo.org/records/21193945",
        ),
    )
}


def attribution(releases, processed: bool) -> str:
    sections = [
        "# Источники и атрибуция", "",
        "Сведения о лицензии применяются по источникам. Идентификаторы кадров, сведения об исходных "
        "публикациях и изменения конкретных изображений приведены в `provenance.csv`.",
        "При дальнейшей передаче сохраните этот документ, уведомления и тексты лицензий. Для CC BY 4.0 "
        "указывайте авторов и источники, сохраняйте лицензионные уведомления и обозначайте новые изменения. "
        "Для CDLA Permissive 2.0 передавайте текст соглашения вместе с данными, включая их изменённые копии.",
    ]
    for entry in releases:
        sections.extend((
            "", f"## {entry.source} — {entry.title}", "", f"Авторы — {entry.authors}.",
            f"Выпуск — {entry.version}. [Исходный выпуск]({entry.release_url}) · "
            f"[Сведения издателя или публикация]({entry.evidence_url})",
            f"Лицензия — [{entry.license}]({entry.license_url}). [Текст]({entry.license}.txt)",
            entry.changes,
        ))
        if processed:
            sections.append("Обработанные копии преобразованы в RGB PNG с сохранением пропорций и полями.")
    return "\n".join(sections) + "\n"
