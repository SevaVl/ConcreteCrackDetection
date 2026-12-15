from dataclasses import replace
from hashlib import sha256

import pytest
import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

import config
from config import TrainingConfig
from src.data_loader import (
    ImageSample,
    PreparedImageDataset,
    TrainAugmentation,
    check_dataloaders,
    create_dataloaders,
    create_datasets,
    test_transform as make_test_transform,
    train_transform,
    validation_transform,
)
from src.dataset import DatasetError
from src.split import DatasetSplitter


@pytest.fixture
def prepared_catalog(dataset, make_split_catalog):
    specs = [
        (f"g-{index}", label) for index in range(6)
        for label in ("crack", "no_crack")
    ]
    make_split_catalog([*specs, ("", "crack"), ("g-extra", "unclassified")])
    info = DatasetSplitter(dataset).run()
    return dataset, info.assignments


def test_transforms_preserve_layout_and_apply_imagenet_normalization():
    image = Image.new("RGB", (224, 224), (0, 128, 255))
    channels = zip((0, 128, 255), config.IMAGENET_MEAN, config.IMAGENET_STD)
    expected = torch.tensor([
        (value / 255 - mean) / std for value, mean, std in channels
    ])
    transformations = (
        train_transform(augment=False),
        validation_transform(),
        make_test_transform(),
    )
    for transformation in transformations:
        output = transformation(image)
        assert output.shape == (3, 224, 224)
        assert output.dtype == torch.float32
        assert torch.allclose(output[:, 2, 3], expected)
        assert torch.equal(output, transformation(image))


def test_seeded_augmentation_is_exclusive_to_train():
    image = Image.new("RGB", (224, 224), (30, 60, 90))
    image.paste((220, 180, 120), (0, 0, 100, 60))
    first = train_transform(seed=18)
    second = train_transform(seed=18)
    baseline = validation_transform()(image)
    assert isinstance(first.transforms[0], TrainAugmentation)
    changed = first(image)
    assert torch.equal(changed, second(image))
    assert not torch.equal(changed, baseline)
    assert torch.equal(train_transform(augment=False)(image), baseline)
    assert torch.equal(make_test_transform()(image), baseline)


def checksums(paths):
    return {path: sha256(path.read_bytes()).hexdigest() for path in paths}


def test_datasets_dataloaders_labels_and_last_batch(prepared_catalog):
    dataset, assignments = prepared_catalog
    original_paths = list(dataset.raw_dir.iterdir())
    processed_paths = list(dataset.processed_dir.iterdir())
    before = checksums([
        *original_paths, *processed_paths, dataset.metadata_csv,
    ])
    settings = replace(TrainingConfig(), batch_size=3)
    result = create_datasets(dataset, settings, include_image_id=True)
    assert tuple(result) == ("train", "validation", "test")
    assert len({id(data) for data in result.values()}) == 3
    image_ids = {s.image_id for data in result.values() for s in data.samples}
    assert image_ids == set(assignments)
    first_train_step = result["train"].transform.transforms[0]
    assert isinstance(first_train_step, TrainAugmentation)
    for name in ("validation", "test"):
        steps = result[name].transform.transforms
        assert not any(isinstance(step, TrainAugmentation) for step in steps)
    loaders = create_dataloaders(result, settings)
    assert len({id(loader) for loader in loaders.values()}) == 3
    assert isinstance(loaders["train"].sampler, RandomSampler)
    assert all(isinstance(loaders[name].sampler, SequentialSampler)
               for name in ("validation", "test"))
    records = {r.image_id: r for r in dataset.read_images()}
    saw_partial_batch = False
    for name, loader in loaders.items():
        assert loader.num_workers == 0
        assert not loader.drop_last
        assert loader.batch_size == 3
        sizes = []
        for images, labels, image_ids in loader:
            sizes.append(images.shape[0])
            assert images.shape[1:] == (3, 224, 224)
            assert images.dtype == torch.float32
            entries = zip(labels.tolist(), image_ids, strict=True)
            for label, image_id in entries:
                assert assignments[image_id] == name
                assert label == config.CLASS_TO_INDEX[records[image_id].label]
        assert len(sizes) == len(loader)
        assert sum(sizes) == len(result[name])
        saw_partial_batch |= sizes[-1] < settings.batch_size
    assert saw_partial_batch
    assert checksums(before) == before
    assert set(dataset.raw_dir.iterdir()) == set(original_paths)
    assert set(dataset.processed_dir.iterdir()) == set(processed_paths)


def test_loader_seed_controls_shuffle_and_augmentations(prepared_catalog):
    catalog, _ = prepared_catalog
    settings = replace(TrainingConfig(), seed=11, batch_size=3)
    first = create_datasets(catalog, settings, include_image_id=True)
    second = create_datasets(catalog, settings, include_image_id=True)
    first = create_dataloaders(first, settings)
    second = create_dataloaders(second, settings)
    for left, right in zip(first["train"], second["train"], strict=True):
        assert torch.equal(left[0], right[0])
        assert torch.equal(left[1], right[1])
        assert left[2] == right[2]
    shape, label = create_datasets(catalog)["validation"][0]
    assert shape.shape == (3, 224, 224)
    assert type(label) is int


def test_diagnostics_only_fetch_test_batch_when_requested(prepared_catalog):
    dataset, _ = prepared_catalog
    sets = create_datasets(dataset)
    loaders = create_dataloaders(sets)
    checked = check_dataloaders(loaders, include_test_batch=True)
    assert all(item.batch_shape == (min(16, item.images), 3, 224, 224)
               for item in checked.values())
    sets["test"].samples[0].path.unlink()
    checked = check_dataloaders(loaders)
    assert checked["test"].batch_shape is None
    with pytest.raises(DatasetError, match="прочитать PNG"):
        check_dataloaders(loaders, include_test_batch=True)


def test_rejects_stale_assignments_after_group_change(prepared_catalog):
    dataset, assignments = prepared_catalog
    image_id = next(iter(assignments))
    dataset.update_annotation(image_id, group_id="new-group")
    with pytest.raises(DatasetError, match="актуальное разделение"):
        create_datasets(dataset)


def test_rejects_invalid_assignments(prepared_catalog):
    dataset, _ = prepared_catalog
    first, *rest = dataset.read_images()
    dataset._save_records([replace(first, split="invalid"), *rest])
    with pytest.raises(DatasetError, match="неизвестное значение split"):
        create_datasets(dataset)


def test_empty_catalog_and_empty_loader_are_rejected(dataset):
    with pytest.raises(DatasetError, match="актуальное разделение"):
        create_datasets(dataset)
    empty = PreparedImageDataset([], train_transform())
    with pytest.raises(DatasetError, match="train пуста"):
        create_dataloaders({"train": empty})


def test_dataset_detects_changed_file_after_creation(prepared_catalog):
    dataset, _ = prepared_catalog
    images = create_datasets(dataset)["train"]
    sample = images.samples[0]
    sample.path.write_bytes(b"corrupted PNG")
    with pytest.raises(DatasetError, match="изменён или повреждён"):
        images[0]
    with pytest.raises(DatasetError, match="актуальное разделение"):
        create_datasets(dataset)


def test_dataset_checks_image_mode_and_decoder(tmp_path):
    invalid_mode = tmp_path / "gray.png"
    Image.new("L", (224, 224), 80).save(invalid_mode)
    digest = checksums([invalid_mode])[invalid_mode]
    sample = ImageSample("sample", invalid_mode, digest, 0)
    images = PreparedImageDataset([sample], validation_transform())
    with pytest.raises(DatasetError, match="должно быть RGB PNG"):
        images[0]
    invalid_mode.write_bytes(b"broken")
    sample = replace(sample, digest=checksums([invalid_mode])[invalid_mode])
    images = PreparedImageDataset([sample], validation_transform())
    with pytest.raises(DatasetError, match="декодировать PNG"):
        images[0]
