#!/usr/bin/env python3
"""Prepare an image-folder dataset and fine-tune ConvNeXt V2 on CUDA."""

import argparse
import csv
import hashlib
import json
import os
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


IMAGE_SIZE = (200, 200)
# Match torchvision ImageFolder, which reads the generated splits.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm",
                    ".tif", ".tiff", ".webp"}
MIN_CLASSES = 6
MIN_IMAGES_PER_CLASS = 100
BATCH_SIZE = 64
UPDATE_FREQ = 4
EPOCHS = 200
SEED = 0
WEIGHT_NAME = "convnextv2_tiny_1k_224_ema.pt"
DEFAULT_PROJECT = Path("C:\\Users\\Administrator\\Desktop\\copper\\copper-foil-defect-classification")


def parse_ratios(raw):
    try:
        values = json.loads(raw, parse_float=Fraction)
    except (ValueError, OverflowError) as exc:
        raise argparse.ArgumentTypeError("比例必须是列表，例如 '[8,1,1]'") from exc
    if not isinstance(values, list) or len(values) != 3 or any(
        type(value) not in (int, Fraction) for value in values
    ):
        raise argparse.ArgumentTypeError("比例必须是恰含三个有限数字的列表")

    train, val, test = values
    if val <= 0 or test < 0 or train < 3 * max(val, test):
        raise argparse.ArgumentTypeError("验证系数须大于 0，测试系数须大于等于 0，训练系数须至少是两者各自的 3 倍")
    total = sum(values)
    return {"train": Fraction(train, total), "val": Fraction(val, total),
            "test": Fraction(test, total)}


def absolute_path(raw):
    path = Path(raw)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError(f"必须提供绝对路径：{path}")
    return path.resolve()


def build_parser():
    parser = argparse.ArgumentParser(description="筛选、去重、划分 200×200 图像后训练并按需测试。")
    parser.add_argument("--ratios", required=True, type=parse_ratios, metavar="[训练,验证,测试]")
    parser.add_argument("--input-path", required=True, type=absolute_path, help="原始数据集绝对路径，一级子目录为类别")
    parser.add_argument("--output-path", required=True, type=absolute_path, help="输出绝对路径，请为每次训练使用新的输出目录")
    parser.add_argument("--project-root", type=absolute_path, default=DEFAULT_PROJECT,
                        help="ConvNeXt-V2 项目绝对路径，默认使用 S635Remote 的项目路径")
    return parser


class InsufficientSamples(ValueError):
    def __init__(self, message, stage, actual, minimum, category=None):
        super().__init__(message)
        self.details = dict(stage=stage, actual=actual, minimum=minimum, category=category)


def list_images(root):
    if not root.is_dir():
        raise ValueError(f"图像数据集目录不存在：{root}")
    classes = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name)
    if len(classes) < MIN_CLASSES:
        raise InsufficientSamples(f"至少需要 {MIN_CLASSES} 个类别子目录（实际 {len(classes)} 个）",
                                  "classes", len(classes), MIN_CLASSES)

    images = {}
    for directory in classes:
        name = directory.name
        if name != name.strip() or any(char in name for char in ":\r\n"):
            raise ValueError(f"类别目录名无法写入标签文件：{directory}")
        if directory.is_symlink():
            raise ValueError(f"类别目录是符号链接：{directory}")
        paths = []
        for path in sorted(directory.rglob("*")):
            if path.is_symlink() and (path.is_dir() or path.suffix.lower() in IMAGE_EXTENSIONS):
                raise ValueError(f"图像或目录是符号链接：{path}")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(path)
        if len(paths) < MIN_IMAGES_PER_CLASS:
            raise InsufficientSamples(f"每个类别至少需要 {MIN_IMAGES_PER_CLASS} 张图像：{directory}（实际 {len(paths)} 张）",
                                      "candidates", len(paths), MIN_IMAGES_PER_CLASS, name)
        images[name] = paths
    return images


def scan_images(root, images):
    from PIL import Image

    hashes = defaultdict(lambda: defaultdict(list))
    exclusions = []
    for category, paths in images.items():
        for path in paths:
            try:
                with path.open("rb") as handle:
                    with Image.open(handle) as image:
                        if image.size != IMAGE_SIZE:
                            exclusions.append((category, path.relative_to(root / category).as_posix(), "尺寸不合规"))
                            continue
                        image.load()
                    handle.seek(0)
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
            except (OSError, Image.DecompressionBombError) as exc:
                raise ValueError(f"无法读取图像：{path}（{exc}）") from exc
            hashes[digest.digest()][category].append(path)
    return hashes, exclusions


def deduplicate(root, images, hashes, exclusions):
    remaining = {category: [] for category in images}
    cross_class = []
    same_class = False
    for group in hashes.values():
        for category, paths in group.items():
            if len(paths) > 1:
                same_class = True
                exclusions.extend(
                    (category, path.relative_to(root / category).as_posix(), "重复图像")
                    for path in paths[1:]
                )
        if len(group) > 1:
            cross_class.append(group)
        else:
            category, paths = next(iter(group.items()))
            remaining[category].append(paths[0])
    return remaining, cross_class, same_class


def write_exclusions(output, exclusions):
    with tempfile.TemporaryDirectory(dir=output, prefix=".exclusions-") as stage:
        report = Path(stage) / "non_include.csv"
        with report.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("类别", "图像名", "排除理由"))
            writer.writerows(sorted(exclusions))
        report.replace(output / report.name)


def quarantine_duplicates(root, output, quarantine, groups):
    if quarantine.is_symlink():
        raise ValueError(f"重复集目录是符号链接：{quarantine}")
    quarantine.mkdir(exist_ok=True)
    moved = []
    number = 1
    try:
        for group in groups:
            while True:
                group_dir = quarantine / f"重复组{number}"
                number += 1
                try:
                    group_dir.mkdir()
                    break
                except FileExistsError:
                    continue
            for category, paths in group.items():
                # Archive redundant copies of a cross-class group separately so
                # re-running after review cannot silently reintroduce them.
                for index, path in enumerate(paths):
                    if index == 0:
                        destination = group_dir / category / path.name
                    else:
                        backup = output / "excluded_duplicates" / group_dir.name
                        destination = backup / path.relative_to(root)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists() or destination.is_symlink():
                        raise FileExistsError(f"重复图像目标已经存在：{destination}")
                    shutil.move(str(path), str(destination))
                    moved.append((path, destination))
    except OSError:
        for path, destination in reversed(moved):
            shutil.move(str(destination), str(path))
        raise


def split_counts(size, ratios):
    # Largest remainder with a one-image minimum for each enabled split.
    targets = {split: size * share for split, share in ratios.items()}
    counts = {split: int(target) for split, target in targets.items()}
    by_remainder = sorted(targets, key=lambda split: targets[split] - counts[split], reverse=True)
    for split in by_remainder[:size - sum(counts.values())]:
        counts[split] += 1
    for split in counts:
        if counts[split] == 0:
            donor = max((other for other in counts if counts[other] > 1),
                        key=lambda other: counts[other] - targets[other])
            counts[donor] -= 1
            counts[split] = 1
    return counts


def create_splits(root, output, remaining, ratios):
    active = {split: ratios[split] for split in ("test", "train", "val") if ratios[split]}
    labels = output / "config" / "class_labels_csd.txt"
    totals = dict.fromkeys(active, 0)
    for category, paths in remaining.items():
        if len(paths) < len(active):
            raise InsufficientSamples(f"类别 {category} 筛选去重后仅有 {len(paths)} 张图像，"
                                      f"至少需要 {len(active)} 张才能覆盖启用的数据集",
                                      "filtered", len(paths), len(active), category)

    rng = random.Random(SEED)
    with tempfile.TemporaryDirectory(dir=output, prefix=".split-") as stage:
        stage = Path(stage)
        for category, paths in remaining.items():
            shuffled = sorted(paths)
            rng.shuffle(shuffled)
            counts = split_counts(len(shuffled), active)
            start = 0
            for split, count in counts.items():
                for source in shuffled[start:start + count]:
                    destination = stage / "data" / split / source.relative_to(root)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
                totals[split] += count
                start += count

        labels.parent.mkdir(exist_ok=True)
        staged_labels = stage / labels.name
        staged_labels.write_text("".join(f"{i}:{name}\n" for i, name in enumerate(remaining)), encoding="utf-8")
        staged_labels.rename(labels)
        try:
            (stage / "data").rename(output / "data")
        except OSError:
            labels.unlink()
            raise
    return labels, totals


def project_worker(entry, arguments):
    """Run the unmodified project entry point with arbitrary category lists."""
    sys.path.insert(0, str(entry.parent))
    import engine_finetune as engine

    evaluate = engine.evaluate

    def evaluate_with_optional_copper_metrics(*args, **kwargs):
        metrics, class_stats = evaluate(*args, **kwargs)
        # The training entry point indexes these metrics even for datasets
        # without 铜瘤. A constant keeps checkpoint ranking category-neutral.
        metrics.setdefault("copper_recall", 0.0)
        metrics.setdefault("copper_precision", 0.0)
        return metrics, class_stats

    engine.evaluate = evaluate_with_optional_copper_metrics
    sys.argv = [str(entry), *arguments]
    runpy.run_path(str(entry), run_name="__main__")


def run_project(entry, arguments, log_path, on_epoch=None):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--_project-worker",
               str(entry), *arguments]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if on_epoch is not None:
        env['COPPER_REPORT_EPOCHS'] = '1'
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, cwd=entry.parent, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", bufsize=1) as process:
            try:
                for line in process.stdout:
                    if on_epoch is not None and line.startswith('COPPER_EPOCH '):
                        on_epoch(**json.loads(line.removeprefix('COPPER_EPOCH ')))
                        continue
                    print(line, end="", flush=True)
                    log.write(line)
            except BaseException:
                process.terminate()
                raise
            code = process.wait()
    if code:
        raise RuntimeError(f"训练或测试进程返回退出码 {code}，日志位于 {log_path}")


def validate_training_size(totals):
    effective_batch = BATCH_SIZE * UPDATE_FREQ
    if totals["train"] < effective_batch:
        raise InsufficientSamples(f"训练集有 {totals['train']} 张图像，至少需要 {effective_batch} 张完成一次优化器更新",
                                  "train_split", totals["train"], effective_batch)


def train_and_test(args, labels, totals, classes, epochs, *, train_dir=None, workers=None, on_epoch=None):
    validate_training_size(totals)
    project = args.project_root
    entry = project / "main_finetune.py"
    weights = project / "weights" / WEIGHT_NAME
    for required in (entry, weights):
        if not required.is_file():
            raise ValueError(f"找不到训练所需文件：{required}")
    output = args.output_path
    data = output / "data"
    if train_dir is None:
        train_dir = output / "train"
        train_dir.mkdir()
    common = ["--model", "convnextv2_tiny", "--device", "cuda", "--batch_size", str(BATCH_SIZE),
              "--update_freq", str(UPDATE_FREQ), "--input_size", str(IMAGE_SIZE[0]),
              "--nb_classes", str(classes), "--seed", str(SEED), "--use_amp", "true",
              "--auto_resume", "false"]
    if workers is not None:
        common.extend(["--num_workers", str(workers)])
    train_options = ["--data_path", str(data), "--output_dir", str(train_dir),
                     "--finetune", str(weights), "--epochs", str(epochs), "--blr", "3.2e-3",
                     "--warmup_epochs", str(min(30, epochs - 1)), "--layer_decay_type", "single",
                     "--layer_decay", "0.9", "--weight_decay", "0.05", "--drop_path", "0.2",
                     "--mixup", "0.8", "--cutmix", "1.0", "--smoothing", "0.1",
                     "--HSVEnhance", "true", "--add_Gauss_Noise", "false", "--save_ckpt_num", "1"]
    run_project(entry, [*common, *train_options, str(labels)], train_dir / "console.log", on_epoch=on_epoch)

    checkpoint = train_dir / "checkpoint-best.pth"
    if not checkpoint.is_file():
        raise RuntimeError(f"训练结束后找不到最佳权重：{checkpoint}")
    print(f"\n===== 训练完成 =====\n最佳权重：{checkpoint}\n类别标签：{labels}\n", flush=True)

    if "test" in totals:
        test_dir = output / "test"
        test_dir.mkdir()
        test_options = ["--eval", "true", "--data_set", "image_folder",
                        "--data_path", str(data / "train"), "--eval_data_path", str(data / "test"),
                        "--resume", str(checkpoint), "--output_dir", str(test_dir)]
        run_project(entry, [*common, *test_options, str(labels)], test_dir / "console.log")


def run_pipeline(args, epochs=EPOCHS):
    root, output = args.input_path, args.output_path
    quarantine = root.with_name(f"{root.name}-重复集")
    for protected in (root, quarantine.resolve()):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("输入目录、输出目录和重复集目录必须互相独立")

    images = list_images(root)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".prepare_train_csd.lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(f"输出目录存在运行锁：{lock}") from exc
    try:
        for path in (output / "data", output / "train", output / "test",
                     output / "config" / "class_labels_csd.txt"):
            if path.exists() or path.is_symlink():
                raise ValueError(f"输出已有文件，请选择新的输出目录：{path}")
        if (output / "config").is_symlink() or (output / "excluded_duplicates").is_symlink():
            raise ValueError("输出目录中的 config 或 excluded_duplicates 是符号链接")

        proportions = "，".join(f"{name} {float(args.ratios[split]):.6%}"
                                for split, name in (("train", "训练"), ("val", "验证"), ("test", "测试")))
        print(f"归一化比例：{proportions}", flush=True)
        hashes, exclusions = scan_images(root, images)
        remaining, cross_class, same_class = deduplicate(root, images, hashes, exclusions)
        write_exclusions(output, exclusions)
        if not same_class and not cross_class:
            print("不存在重复图像", flush=True)
        if same_class:
            print("同类的重复图像已自动去重", flush=True)
        if cross_class:
            quarantine_duplicates(root, output, quarantine, cross_class)
            print(f"不同类之间存在重复图像，请到{quarantine}查看并处理", flush=True)
            return 3

        labels, totals = create_splits(root, output, remaining, args.ratios)
        print("划分结果：" + "，".join(f"{split} {count} 张" for split, count in totals.items()), flush=True)
        train_and_test(args, labels, totals, len(remaining), epochs)
        return 0
    finally:
        lock.rmdir()


def main():
    if sys.argv[1:2] == ["--_project-worker"]:
        project_worker(Path(sys.argv[2]), sys.argv[3:])
        return 0
    args = build_parser().parse_args()
    try:
        return run_pipeline(args)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("运行已中断", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
