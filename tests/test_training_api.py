import os
import subprocess
import json
import shutil
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import uvicorn
from PIL import Image
from api import main, training


class TrainingHTTPTest(unittest.TestCase):
    def test_training_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(main, 'ARTIFACTS', root / 'artifacts'), patch.object(main, 'MODELS', root / 'models'), socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                self.base = f'http://127.0.0.1:{sock.getsockname()[1]}'
                server = uvicorn.Server(uvicorn.Config(main.app, log_level='error'))
                thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]})
                thread.start()
                try:
                    for _ in range(200):
                        if server.started:
                            break
                        time.sleep(.05)
                    self.exercise(root)
                finally:
                    server.should_exit = True
                    thread.join()

    def request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(self.base + path, data=data, headers={'Content-Type': 'application/json'})
        try:
            response = urlopen(request, timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def verify_batch_testing(self, root, classes):
        import torch

        source = root / 'unlabeled'
        source.mkdir()
        nested = source / 'nested'
        nested.mkdir()
        Image.new('L', (200, 200)).save(nested / 'ignored.png')
        payload = dict(dataset_path=str(source), model_id='success')

        def submit(**fields):
            return self.request('/api/testing-jobs', {**payload, **fields})

        # A model's cached class list may contain internal indices instead of the sample set's IDs.
        job_path = root / 'artifacts/sample/outputs/success/job.json'
        job = training.read_json(job_path)
        job['classes'] = [dict(row, source_id=str(row['train_index'])) for row in classes]
        training.write_json(job_path, job)

        class Classifier(torch.nn.Module):
            def forward(self, images):
                logits = images.new_zeros((len(images), len(classes)))
                logits[:, 1] = images[:, 0, 0, 0].sign() * 2
                return logits

        destination = root / 'ai-testing' / 'unlabeled+success.json'
        with patch.object(main, 'TEST_RESULTS', destination.parent), \
                patch.object(main.inference, 'load_classifier', return_value=Classifier()) as load:
            self.assertEqual(submit(model_id='missing')[0], 404)
            self.assertEqual(submit(model_id='train-error')[0], 409)
            self.assertEqual(submit(dataset_id='old-id')[0], 422)
            for field in payload:
                incomplete = {key: value for key, value in payload.items() if key != field}
                self.assertEqual(self.request('/api/testing-jobs', incomplete)[0], 422)
            self.assertEqual(submit(dataset_path='relative')[0], 422)
            self.assertEqual(submit()[0], 422)  # No top-level image.
            load.assert_not_called()
            Image.new('L', (200, 200), 255).save(source / '亮.PNG')
            Image.new('L', (200, 200), 0).save(source / 'dark.bmp')
            self.assertEqual(submit(), (200, {'result_path': str(destination)}))
            load.assert_called_once_with(root / 'artifacts/sample/outputs/success/checkpoint-best.pth', len(classes))
            results = training.read_json(destination)
            self.assertEqual(set(results), {'亮.PNG', 'dark.bmp'})
            self.assertEqual(results['dark.bmp']['class_id'], '007')
            for name, index, logit in [('亮.PNG', 1, 2), ('dark.bmp', 0, -2)]:
                self.assertEqual(results[name]['class_name'], classes[index]['class_name'])
                self.assertEqual(results[name]['class_id'], classes[index]['source_id'])
                logits = torch.zeros(len(classes))
                logits[1] = logit
                self.assertAlmostEqual(results[name]['confidence'], logits.softmax(0)[index].item(), places=6)
            (source / 'bad.png').write_bytes(b'bad image')
            code, error = submit()
            self.assertEqual((code, error['details']['image_name']), (422, 'bad.png'))
            self.assertEqual(training.read_json(destination), results)
            Image.new('L', (199, 200)).save(source / 'bad.png')
            self.assertEqual(submit(), (200, {'result_path': str(destination)}))
            self.assertEqual(training.read_json(destination), results)
            (source / 'dark.bmp').unlink()
            self.assertEqual(submit(), (200, {'result_path': str(destination)}))
            self.assertEqual(training.read_json(destination), {'亮.PNG': results['亮.PNG']})
            with patch.object(main.inference, 'read_json', side_effect=FileNotFoundError):
                code, error = submit()
            self.assertEqual((code, error['details']['dataset_id']), (500, 'sample'))
            self.assertEqual(training.read_json(destination), {'亮.PNG': results['亮.PNG']})
            (source / '亮.PNG').unlink()
            self.assertEqual(submit(), (200, {'result_path': str(destination)}))
            self.assertEqual(training.read_json(destination), {})

    def verify_client(self, app, sample, ids):
        with tempfile.TemporaryDirectory() as directory:
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', 0))
                port = probe.getsockname()[1]
            process = subprocess.Popen([app, '--port', str(port), '--no-open-browser'], cwd=directory)
            try:
                base = f'http://127.0.0.1:{port}'
                for _ in range(150):
                    if process.poll() is not None:
                        self.fail(app.with_name('api_server.log').read_text(encoding='utf-8'))
                    try:
                        with urlopen(base + '/health', timeout=1):
                            break
                    except OSError:
                        time.sleep(.2)
                with urlopen(Request(base + '/classify', data=sample.read_bytes(), headers={'Content-Type':'image/png'})) as response:
                    prediction = json.load(response)
                    self.assertEqual(prediction['decision'], ids[prediction['decision_name']])
                    self.assertEqual(prediction['recommended_label'], ids[prediction['recommended_name']])
            finally:
                if process.poll() is None:
                    subprocess.run(['powershell', '-NoProfile', '-Command',
                                    'Get-Process | Where-Object { '+
                                    '$_.Path -eq $env:COPPER_TEST_EXE } | Stop-Process -Force'],
                                   env={**os.environ, 'COPPER_TEST_EXE': str(app)}, check=True)
                process.wait(timeout=15)

    def exercise(self, root):
        source = root / 'raw'
        source.mkdir()
        labels = source / 'class_labels_csd.txt'
        names = ['z', 'A', 'b', 'C', 'd', 'E']
        def submit(version):
            return self.request('/api/training-jobs', dict(dataset_path=str(source), dataset_id='sample', model_version=version))

        def result(version, expected_http, expected_code):
            code, body = submit(version)
            self.assertEqual(code, 202, body)
            self.assertEqual(body['progress_url'], f'/api/training-jobs/progress?dataset_id=sample&model_version={version}')
            observed_epochs = set()
            for _ in range(3600):
                progress_code, progress = self.request(body['progress_url'])
                if progress_code == 202:
                    if progress['status'] in ('查重', '筛选'):
                        self.assertEqual((progress['current_epoch'], progress['previous_epoch_duration'],
                                          progress['estimated_remaining_time']), (0, 'NAN', '02:00:00'))
                    elif progress['status'] == '训练中':
                        observed_epochs.add(progress['current_epoch'])
                        if progress['current_epoch'] == 2:
                            self.assertRegex(progress['previous_epoch_duration'], r'^\d+:\d{2}:\d{2}$')
                code, state = self.request(body['status_url'])
                if code != 202:
                    break
                time.sleep(.1)
            if expected_http == 200 and code != 200:
                log = root / 'artifacts' / 'sample' / 'outputs' / version / 'package.log'
                if log.exists():
                    print(log.read_text(encoding='utf-8', errors='replace')[-4000:])
            self.assertEqual((code, state['error_code']), (expected_http, expected_code), state)
            progress_code, progress = self.request(body['progress_url'])
            self.assertEqual((progress_code, progress['code']), (202, 202))
            if code == 200:
                self.assertIsNone(progress['error_code'])
                exported = root / 'models' / f'sample+{version}.exe'
                self.assertEqual(progress['model_path'], str(exported))
                self.assertTrue(exported.is_file())
                self.assertNotIn('download_url', progress)
                self.assertNotIn('download_url', state)
                with exported.open('rb') as executable:
                    self.assertEqual(executable.read(2), b'MZ')
                if real:
                    self.verify_client(exported, source / 'z' / '0.png', ids)
                self.assertEqual(progress['status'], '训练结束')
                self.assertEqual(progress['current_epoch'], 2)
                self.assertEqual(progress['estimated_remaining_time'], '00:00:00')
                self.assertRegex(progress['previous_epoch_duration'], r'^\d+:\d{2}:\d{2}$')
                self.assertIn(2, observed_epochs)
            else:
                self.assertEqual(progress['error_code'], expected_code if expected_code is not None else expected_http)
                self.assertEqual(progress['status'], '失败')
                self.assertIsNone(progress['model_path'])
            return state

        labels.write_text('42:z\n42:A\n')
        code, body = submit('duplicate-id')
        self.assertEqual((code, body['error_code']), (422, 0))
        (source / 'z').mkdir()
        labels.write_text('007:A\n')
        code, body = submit('mismatch')
        self.assertEqual((code, body['error_code']), (422, 5))
        self.assertEqual(body['details'], {'missing_labels': ['z'], 'missing_directories': ['A']})
        labels.write_text('007:z\n')
        code, body = submit('few-classes')
        self.assertEqual((code, body['error_code']), (422, 3))
        self.assertEqual((body['details']['actual'], body['details']['minimum']), (1, 6))
        self.assertFalse((root / 'artifacts' / 'sample' / 'outputs' / 'few-classes').exists())
        for query, expected in [('dataset_id=other&model_version=few-classes', 404), ('dataset_id=sample', 422)]:
            http, body = self.request('/api/training-jobs/progress?' + query)
            self.assertEqual((http, body['code'], body['error_code']), (202, 202, expected))
        ids = dict(zip(names, ['41', '007', '80', '20', '21', '42']))
        labels.write_text(''.join(f'{ids[name]}:{name}\n' for name in names))
        for name in names:
            (source / name).mkdir(exist_ok=True)
        result('few-classes', 422, 4)  # Correcting the classes allows reuse of the rejected version.
        for category, name in enumerate(names):
            for i in range(100):
                Image.new('RGB', (200, 200), (category, i, 0)).save(source / name / f'{i}.png')
        conflict = source / 'A' / 'conflict.png'
        shutil.copyfile(source / 'z' / '0.png', conflict)
        state = result('cross-class', 409, 1)
        self.assertTrue((root / state['details']['report']).is_file())
        self.assertTrue(conflict.exists())
        conflict.unlink()
        with patch.object(training, 'train', side_effect=RuntimeError('injected failure')):
            result('train-error', 500, 2)
        dataset = root / 'artifacts' / 'sample'
        mapping = training.read_json(dataset / 'labels' / 'class_mapping.json')
        self.assertEqual(mapping, [dict(class_name=n, train_index=i, source_id=ids[n]) for i, n in enumerate(sorted(names))])
        def finish(dataset, output, totals, count, on_epoch):
            on_epoch(1)
            on_epoch(1, 23)
            on_epoch(2)
            time.sleep(.4)
            on_epoch(2, 22)
            (output / 'checkpoint-best.pth').write_bytes(b'test checkpoint')

        real = os.getenv('COPPER_TEST_REAL_CUDA') == '1'
        def mock_package(checkpoint, mapping, destination):
            destination.parent.mkdir(exist_ok=True)
            destination.write_bytes(b'MZ-test')
            return str(destination)
        with patch.object(main, 'build_package', main.build_package if real else mock_package), patch.object(training.pipeline, 'EPOCHS', 2), patch.object(training, 'train', training.train if real else finish):
            state = result('success', 200, None)
        self.assertEqual(state['split_counts'], {'train': 480, 'val': 120})
        self.assertTrue((root / state['checkpoint']).is_file())
        self.verify_batch_testing(root, state['classes'])
        with patch.object(training, 'train', finish), patch.object(main, 'build_package', side_effect=PermissionError('packaging denied')):
            result('export-failure', 500, 2)
        self.assertFalse((root / 'models' / 'sample+export-failure.exe').exists())
        self.assertEqual(submit('success')[0], 409)
        labels.write_text(labels.read_text().replace('007:', '999:'))
        result('changed', 409, None)
