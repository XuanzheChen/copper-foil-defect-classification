"""Build the downloadable Windows distribution from this job's best weights."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from .training import PROJECT, read_json

PACKAGE_FORMAT = 'exe'
PACKAGE_FORMATS = {
    'exe': ('.exe', '--onefile'),
    'zip': ('.zip', '--onedir'),
}


def package_destination(directory, name, package_format=PACKAGE_FORMAT):
    try:
        extension, _ = PACKAGE_FORMATS[package_format]
    except KeyError as exc:
        raise ValueError(f'不支持的模型包格式：{package_format}') from exc
    return directory / f'{name}{extension}'


def build_package(checkpoint, mapping, destination, package_format=PACKAGE_FORMAT):
    try:
        _, pyinstaller_mode = PACKAGE_FORMATS[package_format]
    except KeyError as exc:
        raise ValueError(f'不支持的模型包格式：{package_format}') from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f'模型包已存在：{destination}')
    log_path = checkpoint.parent / 'package.log'
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary, log_path.open('w', encoding='utf-8') as log:
        stage = Path(temporary)
        onnx = stage / 'copper_classifier.onnx'
        commands = [
            [sys.executable, '-m', 'api.export_onnx', checkpoint, onnx, str(len(read_json(mapping)))],
            [sys.executable, '-m', 'PyInstaller', pyinstaller_mode, '--console', '--noupx', '--noconfirm',
             '--name', 'CopperFoilClassifier', '--distpath', stage / 'dist', '--workpath', stage / 'build',
             '--specpath', stage, '--add-data', f'{mapping};configs', '--add-data', f'{onnx};weights',
             '--collect-binaries', 'onnxruntime', '--exclude-module', 'torch', '--exclude-module', 'torchvision',
             '--exclude-module', 'timm', '--exclude-module', 'onnx', PROJECT / 'api' / 'api_server.py'],
        ]
        for command in commands:
            run = subprocess.run(command, cwd=PROJECT, env={**os.environ, 'PYTHONIOENCODING': 'utf-8',
                                 'PYINSTALLER_CONFIG_DIR': str(stage / 'cache')}, stdout=log, stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(f'{command[2]} 失败，详见 {log_path}')
        distribution = stage / 'dist' / 'CopperFoilClassifier'
        if package_format == 'exe':
            executable = stage / 'dist' / 'CopperFoilClassifier.exe'
            executable.rename(destination)
        else:
            executable = distribution / 'CopperFoilClassifier.exe'
            internal = distribution / '_internal'
            if not executable.is_file() or not internal.is_dir():
                raise RuntimeError('PyInstaller 未生成完整的目录版程序')
            archive_path = stage / 'CopperFoilClassifier.zip'
            with ZipFile(archive_path, 'w', ZIP_DEFLATED, compresslevel=1) as archive:
                for path in sorted(distribution.rglob('*')):
                    if path.is_file():
                        archive.write(path, path.relative_to(distribution).as_posix())
            archive_path.rename(destination)
    return str(destination)
