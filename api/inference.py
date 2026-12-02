"""Run a trained classifier on a flat directory of unlabeled images."""
import argparse
from types import SimpleNamespace

from prepare_train_csd import IMAGE_EXTENSIONS, IMAGE_SIZE

from .training import Problem, read_json


def read_dataset_classes(dataset):
    try:
        rows = read_json(dataset / 'labels' / 'class_mapping.json')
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
        raise Problem(500, '无法读取训练样本集的类别映射', dataset_id=dataset.name, reason=str(exc)) from exc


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


def predict_directory(source, checkpoint, classes):
    try:
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())
    except OSError as exc:
        raise Problem(422, '无法读取测试集目录', dataset_path=str(source)) from exc
    if not paths:
        raise Problem(422, '测试集目录下没有支持的图片')

    import torch
    from datasets import ImageSizeMismatch, build_transform, load_grayscale_image
    from PIL import Image

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_classifier(checkpoint, len(classes)).to(device)
    transform = build_transform(False, SimpleNamespace(input_size=IMAGE_SIZE[0]))
    results = {}
    batch_size = 32
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            accepted_paths = []
            tensors = []
            for path in paths[start:start + batch_size]:
                try:
                    tensors.append(transform(load_grayscale_image(path)))
                except ImageSizeMismatch:
                    continue
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    raise Problem(422, '图片无法读取', image_name=path.name) from exc
                accepted_paths.append(path)
            if not tensors:
                continue
            logits = model(torch.stack(tensors).to(device))
            if not torch.isfinite(logits).all():
                raise Problem(500, '模型输出包含无效数值')
            confidence, indices = logits.softmax(dim=1).max(dim=1)
            for path, index, score in zip(accepted_paths, indices.tolist(), confidence.tolist()):
                category = classes[index]
                results[path.name] = dict(class_id=category['source_id'], class_name=category['class_name'],
                                          confidence=score)
    return results
