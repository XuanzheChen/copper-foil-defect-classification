from errno import EXDEV
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from api import packaging


class PackagingTests(unittest.TestCase):
    def test_package_destination_supports_all_formats(self):
        directory = Path('models')

        self.assertEqual(
            packaging.package_destination(directory, 'dataset+version'),
            directory / 'dataset+version.exe',
        )
        self.assertEqual(
            packaging.package_destination(directory, 'dataset+version', 'zip'),
            directory / 'dataset+version.zip',
        )
        self.assertEqual(
            packaging.package_destination(directory, 'dataset+version', 'installer'),
            directory / 'dataset+version-setup.exe',
        )
        self.assertEqual(
            packaging.package_destination(directory, 'dataset+version', 'gold-installer'),
            directory / 'dataset+version-gold-setup.exe',
        )

    def test_zip_contains_onedir_executable_and_internal_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint-best.pth'
            checkpoint.write_bytes(b'checkpoint')
            mapping = root / 'class_mapping.json'
            mapping.write_text('[{"train_index": 0}, {"train_index": 1}]', encoding='utf-8')
            destination = root / 'model.zip'

            def run(command, **kwargs):
                if command[2] == 'api.export_onnx':
                    Path(command[4]).write_bytes(b'onnx')
                elif command[2] == 'PyInstaller':
                    self.assertIn('--onedir', command)
                    self.assertNotIn('--onefile', command)
                    distribution = Path(command[command.index('--distpath') + 1]) / 'CopperFoilClassifier'
                    (distribution / '_internal' / 'weights').mkdir(parents=True)
                    (distribution / 'CopperFoilClassifier.exe').write_bytes(b'MZ')
                    (distribution / '_internal' / 'weights' / 'copper_classifier.onnx').write_bytes(b'onnx')
                    (distribution / '_internal' / 'configs').mkdir()
                    (distribution / '_internal' / 'configs' / 'class_mapping.json').write_bytes(b'[]')
                return SimpleNamespace(returncode=0)

            with patch.object(packaging.subprocess, 'run', side_effect=run):
                result = packaging.build_package(checkpoint, mapping, destination, 'zip')

            self.assertEqual(result, str(destination))
            with ZipFile(destination) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        'CopperFoilClassifier.exe',
                        '_internal/weights/copper_classifier.onnx',
                        '_internal/configs/class_mapping.json',
                    },
                )
                self.assertEqual(archive.read('CopperFoilClassifier.exe'), b'MZ')

    def test_default_build_creates_onefile_executable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint-best.pth'
            checkpoint.write_bytes(b'checkpoint')
            mapping = root / 'class_mapping.json'
            mapping.write_text('[{"train_index": 0}, {"train_index": 1}]', encoding='utf-8')
            destination = root / 'model.exe'

            def run(command, **kwargs):
                if command[2] == 'api.export_onnx':
                    Path(command[4]).write_bytes(b'onnx')
                elif command[2] == 'PyInstaller':
                    self.assertIn('--onefile', command)
                    self.assertNotIn('--onedir', command)
                    distribution = Path(command[command.index('--distpath') + 1])
                    distribution.mkdir(parents=True)
                    (distribution / 'CopperFoilClassifier.exe').write_bytes(b'MZ')
                return SimpleNamespace(returncode=0)

            with patch.object(packaging.subprocess, 'run', side_effect=run):
                result = packaging.build_package(checkpoint, mapping, destination)

            self.assertEqual(result, str(destination))
            self.assertEqual(destination.read_bytes(), b'MZ')

    def test_installer_compiles_fresh_onedir_output_and_publishes_only_one_exe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint-best.pth'
            mapping = root / 'class_mapping.json'
            mapping.write_text('[]', encoding='utf-8')
            compiler = root / 'makensis.exe'
            compiler.touch()
            destination = root / 'model-setup.exe'
            steps = []

            def run(command, **kwargs):
                if command[0] == compiler:
                    steps.append('NSIS')
                    script = Path(command[-1])
                    distribution = script.parent / 'dist' / 'CopperFoilClassifier'
                    self.assertTrue((distribution / 'CopperFoilClassifier.exe').is_file())
                    self.assertTrue((distribution / '_internal' / 'weights' / 'copper_classifier.onnx').is_file())
                    self.assertFalse(list(script.parent.rglob('*.zip')))
                    output = script.parent / 'setup'
                    (output / 'CopperFoilClassifier-setup.exe').write_bytes(b'MZ-setup')
                elif command[2] == 'PyInstaller':
                    steps.append('PyInstaller')
                    self.assertIn('--onedir', command)
                    distribution = Path(command[command.index('--distpath') + 1]) / 'CopperFoilClassifier'
                    (distribution / '_internal' / 'weights').mkdir(parents=True)
                    (distribution / '_internal' / 'weights' / 'copper_classifier.onnx').write_bytes(b'onnx')
                    (distribution / 'CopperFoilClassifier.exe').write_bytes(b'MZ-runtime')
                else:
                    steps.append(command[2])
                    Path(command[4]).write_bytes(b'onnx')
                return SimpleNamespace(returncode=0)

            with patch.dict(packaging.os.environ, COPPER_MAKENSIS_PATH=str(compiler)), \
                    patch.object(packaging.subprocess, 'run', side_effect=run):
                self.assertEqual(packaging.build_package(checkpoint, mapping, destination, 'installer'), str(destination))

            self.assertEqual(steps, ['api.export_onnx', 'PyInstaller', 'NSIS'])
            self.assertEqual(destination.read_bytes(), b'MZ-setup')
            self.assertIn('[NSIS]', checkpoint.with_name('package.log').read_text(encoding='utf-8'))

            destination = root / 'failed-setup.exe'

            def fail_compiler(command, **kwargs):
                if command[0] == compiler:
                    print('compiler diagnostics', file=kwargs['stdout'])
                    return SimpleNamespace(returncode=2)
                return run(command, **kwargs)

            with patch.dict(packaging.os.environ, COPPER_MAKENSIS_PATH=str(compiler)), \
                    patch.object(packaging.subprocess, 'run', side_effect=fail_compiler):
                with self.assertRaisesRegex(RuntimeError, 'NSIS'):
                    packaging.build_package(checkpoint, mapping, destination, 'installer')

            self.assertFalse(destination.exists())
            self.assertIn('compiler diagnostics', checkpoint.with_name('package.log').read_text(encoding='utf-8'))

    def test_gold_installer_packages_cuda_entry_and_rooted_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            mapping = stage / 'class_mapping.json'
            mapping.write_text('[]', encoding='utf-8')
            compiler = stage / 'makensis.exe'
            compiler.touch()
            distribution = stage / 'dist' / 'CopperFoilClassifier'
            commands = []

            def run(label, command):
                commands.append(label)
                if label == 'PyInstaller':
                    self.assertEqual(command[-1].name, 'gold_server.py')
                    self.assertIn('--onedir', command)
                    (distribution / '_internal').mkdir(parents=True)
                    (distribution / 'CopperFoilClassifier.exe').touch()
                elif label == 'payload.zip':
                    self.assertEqual(command[-3:], ['-C', distribution.parent, distribution.name])
                    (stage / 'payload.zip').write_bytes(b'ZIP')
                elif label == 'NSIS':
                    self.assertIn('/DGOLD_PAYLOAD', command)
                    self.assertEqual((stage / 'install.ps1').read_bytes(),
                                     Path(packaging.__file__).with_name('gold_install.ps1').read_bytes())
                    (stage / 'setup' / 'CopperFoilClassifier-setup.exe').write_bytes(b'MZ-ZIP')

            with patch.dict(packaging.os.environ, COPPER_MAKENSIS_PATH=str(compiler)):
                installer = packaging.build_in_stage(stage / 'checkpoint-best.pth', mapping, 'gold-installer',
                                                     '--onedir', stage, run)
            self.assertEqual(installer.read_bytes(), b'MZ-ZIP')
            self.assertEqual(commands, ['api.export_onnx', 'PyInstaller', 'payload.zip', 'NSIS'])

    def test_publish_across_drives_stages_copy_before_renaming(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / 'build.exe'
            package.write_bytes(b'MZ-setup')
            destination = root / 'model-setup.exe'
            rename = Path.rename

            def rename_cross_drive(path, target):
                if path == package:
                    raise OSError(EXDEV, 'different drives')
                return rename(path, target)

            with patch.object(Path, 'rename', rename_cross_drive):
                packaging.publish_package(package, destination)

            self.assertEqual(destination.read_bytes(), b'MZ-setup')
            self.assertEqual(set(root.iterdir()), {package, destination})

    def test_unknown_package_format_is_rejected(self):
        with self.assertRaises(ValueError):
            packaging.package_destination(Path('models'), 'model', 'unknown')


if __name__ == '__main__':
    unittest.main()
