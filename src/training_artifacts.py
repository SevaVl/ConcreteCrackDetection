"""Файлы отдельного эксперимента обучения."""

from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
from uuid import uuid4

import torch

from src.storage import atomic_output, write_csv, write_json

METRICS = ("images", "loss", "accuracy", "precision", "recall", "f1")
HISTORY_COLUMNS = (
    "epoch", "duration_seconds", "learning_rate",
    *(f"{phase}_{metric}" for phase in ("train", "validation") for metric in METRICS),
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Experiment:
    def __init__(self, root: Path, info: dict) -> None:
        self.root = root
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}-{uuid4().hex}"
        self.reports = root / "reports" / "training" / self.run_id
        self.models = root / "models" / "runs" / self.run_id
        self.reports.mkdir(parents=True, exist_ok=False)
        self.info = info
        self.summary = {
            "run_id": self.run_id, "started_at": utc_now(), "finished_at": None,
            "status": "running", "reason": None, "duration_seconds": 0.0,
            "config": info, "history": [], "best": None,
        }
        write_json(self.reports / "config.json", info)
        self._commit(self.summary)
        self.log("Эксперимент подготовлен.")

    def _commit(self, summary: dict) -> None:
        # Summary выбирает контрольную точку и содержит полную историю.
        write_json(self.reports / "summary.json", summary)
        self.summary = summary
        write_csv(self.reports / "history.csv", HISTORY_COLUMNS, summary["history"])

    def set_config(self, **fields) -> None:
        self.info = self.info | fields
        write_json(self.reports / "config.json", self.info)
        self._commit(self.summary | {"config": self.info})

    def log(self, message: str) -> None:
        with (self.reports / "training.log").open("a", encoding="utf-8") as stream:
            stream.write(f"{utc_now()} {message}\n")

    def finish_epoch(self, row: dict, model, improved: bool, elapsed: float) -> None:
        best = self.summary["best"]
        if improved:
            # Новая контрольная точка получает собственный путь. Старую можно
            # прочитать даже при прерывании между записью весов и summary.
            folder = self.models / f"epoch-{row['epoch']:04d}"
            folder.mkdir(parents=True, exist_ok=False)
            weights = folder / "best_model.pth"
            metadata = folder / "model_metadata.json"
            with atomic_output(weights, binary=True) as stream:
                torch.save(model.state_dict(), stream)
            best = {
                "epoch": row["epoch"], "validation_loss": row["validation_loss"],
                "weights": weights.relative_to(self.root).as_posix(),
                "weights_sha256": sha256_file(weights),
                "metadata": metadata.relative_to(self.root).as_posix(),
                "metrics": row,
            }
            write_json(metadata, self.info | {"run_id": self.run_id, "best": best})
        self._commit(self.summary | {
            "history": [*self.summary["history"], row], "best": best,
            "duration_seconds": elapsed,
        })
        self.log(f"Эпоха {row['epoch']} завершена. Validation Loss {row['validation_loss']:.6f}.")

    def finish(self, status: str, reason: str, elapsed: float) -> None:
        self._commit(self.summary | {
            "status": status, "reason": reason, "finished_at": utc_now(),
            "duration_seconds": elapsed,
        })
        self.log(f"{status}: {reason}")


def history(root: Path) -> list[dict]:
    result = []
    for path in sorted((root / "reports" / "training").glob("*/summary.json"), reverse=True):
        try:
            report = json.loads(path.read_bytes())
        except (OSError, ValueError) as error:
            raise OSError(f"Не удалось прочитать отчёт {path.parent.name}.") from error
        result.append(report)
    return result
