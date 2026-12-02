"""Build and reuse dataset artifacts for the local training API."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import prepare_train_csd as pipeline

PROJECT = Path(__file__).resolve().parents[1]
RATIOS = pipeline.parse_ratios("[8,2,0]")


class Problem(Exception):
    def __init__(self, http_status, message, code=None, **details):
        super().__init__(message)
        self.http_status = http_status
        self.payload = dict(error_code=code, message=message, details=details)


def write_json(path, value):
    stream = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, suffix='.tmp', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_labels(root):
    file = root / "class_labels_csd.txt"
    if not file.is_file():
        raise Problem(422, "样本集缺少 class_labels_csd.txt")
    labels = {}
    seen = {}
    for line, raw in enumerate(file.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        source_id, sep, category = raw.strip().partition(":")
        source_id, category = source_id.strip(), category.strip()
        if not sep or not source_id or not category or ":" in category:
            raise Problem(422, "标签格式应为 原始ID:类别名", line=line)
        if source_id in seen:
            raise Problem(422, "原始类别 ID 重复", 0, source_id=source_id,
                          occurrences=[seen[source_id], dict(line=line, category=category)])
        if category in labels:
            raise Problem(422, "类别名称重复", category=category, line=line)
        seen[source_id] = dict(line=line, category=category)
        labels[category] = source_id
    directories = {p.name for p in root.iterdir() if p.is_dir()}
    if labels.keys() != directories:
        raise Problem(422, "标签与一级类别目录不一致", code=5, missing_labels=sorted(directories-labels.keys()),
                      missing_directories=sorted(labels.keys()-directories))
    return labels


def snapshot(root, images, labels):
    # Include even rejected candidates so changing a dataset cannot reuse an older split.
    digest = hashlib.sha256()
    digest.update(json.dumps(labels, sort_keys=True).encode())
    for paths in images.values():
        for path in paths:
            file_hash = hashlib.sha256()
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    file_hash.update(chunk)
            digest.update(path.relative_to(root).as_posix().encode() + b'\0' + file_hash.digest())
    return digest.hexdigest()


def prepare(root, dataset, output, labels, on_filtering):
    images = pipeline.list_images(root)
    fingerprint = snapshot(root, images, labels)
    manifest = dataset / 'dataset.json'
    report = 'non_include.csv'
    if manifest.exists():
        previous = read_json(manifest)
        if previous['fingerprint'] != fingerprint:
            raise Problem(409, '样本集内容已变化，请使用新的 dataset_id')
        shutil.copyfile(dataset / 'labels' / report, output / report)
        return previous['totals']

    hashes, exclusions = pipeline.scan_images(root, images)
    remaining, conflicts, _ = pipeline.deduplicate(root, images, hashes, exclusions)
    pipeline.write_exclusions(output, exclusions)
    if conflicts:
        groups = [{name: [p.relative_to(root).as_posix() for p in paths]
                   for name, paths in group.items()} for group in conflicts]
        filename = 'cross_class_duplicates.json'
        write_json(output / filename, groups)
        raise Problem(409, '跨类别存在重复图像', 1, count=len(groups), first_group=groups[0],
                      report=(output / filename).relative_to(dataset.parents[1]).as_posix())

    on_filtering()
    with tempfile.TemporaryDirectory(dir=dataset, prefix='.prepare-') as temporary:
        stage = Path(temporary)
        train_labels, totals = pipeline.create_splits(root, stage, remaining, RATIOS)
        pipeline.validate_training_size(totals)
        from torchvision.datasets.folder import find_classes
        classes, indices = find_classes(str(stage / 'data' / 'train'))
        expected = [f'{indices[name]}:{name}' for name in classes]
        if train_labels.read_text(encoding='utf-8').splitlines() != expected:
            raise RuntimeError('训练标签与数据加载器索引不一致')
        mapping = [dict(train_index=indices[name], source_id=labels[name], class_name=name) for name in classes]
        write_json(train_labels.parent / 'class_mapping.json', mapping)
        shutil.copyfile(output / report, train_labels.parent / report)
        if read_labels(root) != labels or snapshot(root, pipeline.list_images(root), labels) != fingerprint:
            raise Problem(409, '准备期间样本集发生变化，请重新提交')
        # dataset.json commits both directories. Recover an interrupted publication on retry.
        for source, target in [(stage / 'data', dataset / 'data'), (train_labels.parent, dataset / 'labels')]:
            if target.exists():
                target.rename(stage / ('incomplete-' + target.name))
            source.rename(target)
        write_json(manifest, dict(fingerprint=fingerprint, totals=totals))
    return totals


def train(dataset, output, totals, count, on_epoch):
    args = SimpleNamespace(project_root=PROJECT, output_path=dataset)
    pipeline.train_and_test(args, dataset / 'labels' / 'class_labels_csd.txt', totals,
                            count, pipeline.EPOCHS, train_dir=output, workers=0, on_epoch=on_epoch)
