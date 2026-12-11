"""Build the downloadable Windows distribution from this job's best weights."""
import os
from errno import EXDEV
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from .training import PROJECT, read_json

PACKAGE_FORMAT = 'exe'
PACKAGE_FORMATS = {
    'exe': ('.exe', '--onefile'),
    'zip': ('.zip', '--onedir'),
    'installer': ('-setup.exe', '--onedir'),
    'gold-installer': ('-gold-setup.exe', '--onedir'),
}


def package_destination(directory, name, package_format=PACKAGE_FORMAT):
    try:
        extension, _ = PACKAGE_FORMATS[package_format]
    except KeyError as exc:
        raise ValueError(f'不支持的模型包格式：{package_format}') from exc
    return directory / f'{name}{extension}'


def publish_package(package, destination):
    try:
        package.rename(destination)
    except OSError as exc:
        if exc.errno != EXDEV:
            raise
        with tempfile.TemporaryDirectory(prefix='.publish-', dir=destination.parent) as temporary:
            staged_package = Path(temporary) / 'package'
            shutil.copyfile(package, staged_package)
            staged_package.rename(destination)


def build_package(checkpoint, mapping, destination, package_format=PACKAGE_FORMAT):
    try:
        _, pyinstaller_mode = PACKAGE_FORMATS[package_format]
    except KeyError as exc:
        raise ValueError(f'不支持的模型包格式：{package_format}') from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f'模型包已存在：{destination}')
    log_path = checkpoint.parent / 'package.log'
    with log_path.open('w', encoding='utf-8') as log, tempfile.TemporaryDirectory(prefix='copper-') as temporary:
        stage = Path(temporary)
        environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYINSTALLER_CONFIG_DIR': str(stage / 'cache')}

        def run_command(label, command):
            print(f'\n[{label}]', file=log, flush=True)
            try:
                run = subprocess.run(command, cwd=PROJECT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            except OSError as exc:
                raise RuntimeError(f'{label} 无法启动，详见 {log_path}') from exc
            if run.returncode:
                raise RuntimeError(f'{label} 失败，详见 {log_path}')

        try:
            package = build_in_stage(checkpoint, mapping, package_format, pyinstaller_mode, stage, run_command)
            publish_package(package, destination)
        except Exception as exc:
            print(f'\n{exc}', file=log, flush=True)
            if exc.__cause__ is not None:
                print(exc.__cause__, file=log, flush=True)
            raise
    return str(destination)


def build_in_stage(checkpoint, mapping, package_format, pyinstaller_mode, stage, run_command):
    gold = package_format == 'gold-installer'
    if gold or package_format == 'installer':
        compiler = os.getenv('COPPER_MAKENSIS_PATH') or shutil.which('makensis.exe')
        if not compiler or not Path(compiler).is_file():
            raise RuntimeError('请将 COPPER_MAKENSIS_PATH 设置为训练服务器上的 makensis.exe 路径')
        compiler = Path(compiler).resolve()

    onnx = stage / 'copper_classifier.onnx'
    run_command('api.export_onnx', [
        sys.executable, '-m', 'api.export_onnx', checkpoint, onnx, str(len(read_json(mapping))),
    ])
    run_command('PyInstaller', [
        sys.executable, '-m', 'PyInstaller', pyinstaller_mode, '--console', '--noupx', '--noconfirm',
        '--name', 'CopperFoilClassifier', '--distpath', stage / 'dist', '--workpath', stage / 'build',
        '--specpath', stage, '--add-data', f'{mapping};configs', '--add-data', f'{onnx};weights',
        '--collect-binaries', 'onnxruntime', '--exclude-module', 'torch', '--exclude-module', 'torchvision',
        '--exclude-module', 'timm', '--exclude-module', 'onnx',
        PROJECT / 'api' / ('gold_server.py' if gold else 'api_server.py'),
    ])
    if package_format == 'exe':
        return stage / 'dist' / 'CopperFoilClassifier.exe'

    distribution = stage / 'dist' / 'CopperFoilClassifier'
    if not (distribution / 'CopperFoilClassifier.exe').is_file() or not (distribution / '_internal').is_dir():
        raise RuntimeError('PyInstaller 未生成完整的目录版程序')
    if gold or package_format == 'installer':
        output = stage / 'setup'
        output.mkdir()
        script = stage / 'installer.nsi'
        shutil.copyfile(Path(__file__).with_name('installer.nsi'), script)
        if gold:
            shutil.copyfile(Path(__file__).with_name('gold_install.ps1'), stage / 'install.ps1')
            run_command('payload.zip', ['tar.exe', '-a', '-c', '-f', stage / 'payload.zip',
                                        '-C', distribution.parent, distribution.name])
            run_command('NSIS', [compiler, '/V3', '/DGOLD_PAYLOAD', script])
        else:
            run_command('NSIS', [compiler, '/V3', script])
        installer = output / 'CopperFoilClassifier-setup.exe'
        if not installer.is_file() or not installer.stat().st_size or set(output.iterdir()) != {installer}:
            raise RuntimeError('未生成完整的单文件安装包')
        if gold and installer.stat().st_size <= (stage / 'payload.zip').stat().st_size:
            raise RuntimeError('安装包未包含完整的 payload.zip')
        return installer

    archive_path = stage / 'CopperFoilClassifier.zip'
    with ZipFile(archive_path, 'w', ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(distribution.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(distribution).as_posix())
    return archive_path
