"""Build the downloadable Windows distribution from this job's best weights."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .training import PROJECT, read_json


def build_package(checkpoint, mapping, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f'安装包已存在：{destination}')
    log_path = checkpoint.parent / 'package.log'
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary, log_path.open('w', encoding='utf-8') as log:
        stage = Path(temporary)
        onnx = stage / 'copper_classifier.onnx'
        commands = [
            [sys.executable, '-m', 'api.export_onnx', checkpoint, onnx, str(len(read_json(mapping)))],
            [sys.executable, '-m', 'PyInstaller', '--onefile', '--console', '--noupx', '--noconfirm',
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
        executable = stage / 'dist' / 'CopperFoilClassifier.exe'
        executable.rename(destination)
    return str(destination)
