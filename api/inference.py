"""Run a trained classifier on a flat directory of unlabeled images."""
import argparse
from types import SimpleNamespace

from prepare_train_csd import IMAGE_EXTENSIONS, IMAGE_SIZE

from .training import Problem, read_json


def read_class_mapping(path, dataset_id):
    try:
        rows = read_json(path)
        if not isinstance(rows, list) or not rows:
            raise ValueError('类别映射为空或格式无效')
        classes = sorted(rows, key=lambda row: row['train_index'])
        for index, row in enumerate(classes):
            if type(row['train_index']) is not int or row['train_index'] != index:
                raise ValueError('训练类别索引必须从 0 开始连续且唯一')
            if not all(isinstance(row[key], str) and row[key].strip() for key in ('source_id', 'class_name')):
                raise ValueError('缺少实际类别 ID 或名称')
        if len({row['source_id'] for row in classes}) != len(classes):
            raise ValueError('实际类别 ID 重复')
        return classes
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise Problem(500, '无法读取训练样本集的类别映射', dataset_id=dataset_id, reason=str(exc)) from exc


def read_dataset_classes(dataset):
    return read_class_mapping(dataset / 'labels' / 'class_mapping.json', dataset.name)


def load_classifier(checkpoint_path, class_count):
    import torch
    from models.self.convnextv2_modified import convnextv2_tiny

    model = convnextv2_tiny(num_classes=class_count, drop_path_rate=0.0, head_init_scale=0.001)
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or 'model' not in checkpoint:
        raise ValueError("checkpoint must contain a 'model' state dictionary")
    model.load_state_dict(checkpoint['model'])
    return model.eval()


def directory_images(source):
    try:
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())
    except OSError as exc:
        raise Problem(422, '无法读取测试集目录', dataset_path=str(source)) from exc
    if not paths:
        raise Problem(422, '测试集目录下没有支持的图片')
    return paths


def predict_directory(source, checkpoint, classes):
    return predict_images(directory_images(source), checkpoint, classes)


def predict_images(paths, checkpoint, classes, *, on_batch=None):
    import torch
    from datasets import ImageSizeMismatch, build_transform, load_grayscale_image
    from PIL import Image

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_classifier(checkpoint, len(classes)).to(device)
    transform = build_transform(False, SimpleNamespace(input_size=IMAGE_SIZE[0]))
    samples_by_class = [[] for _ in classes]
    batch_size = 32
    skipped = 0
    if on_batch:
        on_batch(0, 0)
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            accepted_paths = []
            tensors = []
            batch = paths[start:start + batch_size]
            for path in batch:
                try:
                    tensors.append(transform(load_grayscale_image(path)))
                except ImageSizeMismatch:
                    skipped += 1
                    continue
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    raise Problem(422, '图片无法读取', image_name=path.name) from exc
                accepted_paths.append(path)
            if tensors:
                logits = model(torch.stack(tensors).to(device))
                if not torch.isfinite(logits).all():
                    raise Problem(500, '模型输出包含无效数值')
                probabilities = logits.softmax(dim=1)
                top_confidences, top_indices = probabilities.topk(2, dim=1)
                for path, indices, scores in zip(
                        accepted_paths, top_indices.tolist(), top_confidences.tolist()):
                    index, second_index = indices
                    confidence, second_confidence = scores
                    samples_by_class[index].append({
                        'image_name': path.name,
                        'confidence': confidence,
                        'second_label': classes[second_index]['source_id'],
                        'second_name': classes[second_index]['class_name'],
                        'second_confidence': second_confidence,
                    })
            if on_batch:
                on_batch(start + len(batch), skipped)
    return {
        category['source_id']: {'class_name': category['class_name'], 'samples': samples}
        for category, samples in zip(classes, samples_by_class) if samples
    }
