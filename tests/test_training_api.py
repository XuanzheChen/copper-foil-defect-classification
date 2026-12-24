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
        data = payload if isinstance(payload, bytes) or payload is None else json.dumps(payload).encode()
        request = Request(self.base + path, data=data, headers={'Content-Type': 'application/json'})
        try:
            response = urlopen(request, timeout=10)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def verify_batch_testing(self, root, classes):
        import torch

        original_labels = training.read_labels(root / 'raw')
        original_classes = {source_id: category for category, source_id in original_labels.items()}
        for row in classes:
            self.assertEqual(original_classes[row['source_id']], row['class_name'])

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
            Image.new('L', (200, 200), 0).save(source / 'dark2.bmp')
            self.assertEqual(submit(), (200, {'result_path': str(destination)}))
            load.assert_called_once_with(root / 'artifacts/sample/outputs/success/checkpoint-best.pth', len(classes))
            results = training.read_json(destination)
            bright_id = classes[1]['source_id']
            self.assertEqual(set(results), {'007', bright_id})
            for class_id, names, index, logit in [('007', ['dark.bmp', 'dark2.bmp'], 0, -2),
                                                 (bright_id, ['亮.PNG'], 1, 2)]:
                group = results[class_id]
                self.assertEqual(group['class_name'], classes[index]['class_name'])
                self.assertCountEqual([sample['image_name'] for sample in group['samples']], names)
                logits = torch.zeros(len(classes))
                logits[1] = logit
                probabilities = logits.softmax(0)
                ranked_indices = probabilities.argsort(descending=True).tolist()
                top_index, second_index = ranked_indices
                for sample in group['samples']:
                    self.assertEqual(set(sample), {
                        'image_name', 'confidence', 'second_label', 'second_name', 'second_confidence',
                    })
                    self.assertAlmostEqual(sample['confidence'], probabilities[top_index].item(), places=6)
                    self.assertEqual(sample['second_label'], classes[second_index]['source_id'])
                    self.assertEqual(sample['second_name'], classes[second_index]['class_name'])
                    self.assertAlmostEqual(
                        sample['second_confidence'], probabilities[second_index].item(), places=6)
            selected_payload = dict(payload, image_names=['dark.bmp', 'dark2.bmp'])
            with patch.object(main, 'write_json', side_effect=AssertionError('selected endpoint must not write a file')):
                code, selected = self.request('/api/testing-jobs/selected-results', selected_payload)
            self.assertEqual(code, 200)
            self.assertEqual(set(selected), {'007'})
            self.assertEqual(selected['007']['class_name'], original_classes['007'])
            self.assertEqual(selected['007']['samples'][0]['second_label'], classes[1]['source_id'])
            self.assertEqual(selected['007']['samples'][0]['second_name'], classes[1]['class_name'])
            self.assertCountEqual([row['image_name'] for row in selected['007']['samples']],
                                  ['dark.bmp', 'dark2.bmp'])
            calls_before_invalid_selection = load.call_count
            code, error = self.request('/api/testing-jobs/selected-results',
                                       dict(payload, image_names=['dark.bmp', 'missing.png']))
            self.assertEqual((code, error['error_code'], error['message']),
                             (422, 31, '测试集目录缺少指定图片'))
            self.assertEqual(error['details']['missing_images'], ['missing.png'])
            self.assertEqual(load.call_count, calls_before_invalid_selection)
            for names in ([], ['../dark.bmp'], ['dark.bmp', 'dark.bmp']):
                code, error = self.request('/api/testing-jobs/selected-results',
                                           dict(payload, image_names=names))
                self.assertEqual((code, error['error_code']), (422, 30))
            Image.new('L', (200, 200)).save(source / 'notes.txt', format='PNG')
            code, error = self.request('/api/testing-jobs/selected-results',
                                       dict(payload, image_names=['notes.txt']))
            self.assertEqual((code, error['error_code']), (422, 32))
            (source / 'notes.txt').unlink()
            async_route = '/api/testing-jobs?async=true'
            def wait_for_test(url):
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    status, progress = self.request(url)
                    self.assertEqual(status, 200)
                    if progress['status'] in ('succeeded', 'failed'):
                        return progress
                    time.sleep(.02)
                self.fail('Timed out waiting for batch test')

            self.assertEqual(self.request('/api/testing-jobs/' + '0' * 32 + '/progress')[0], 404)
            self.assertEqual(self.request(async_route, dict(payload, model_id='missing'))[0], 404)
            Image.new('L', (199, 200)).save(source / 'wrong-size.png')
            code, accepted = self.request(async_route, payload)
            self.assertEqual(code, 202)
            self.assertEqual(accepted['progress_url'], f"/api/testing-jobs/{accepted['job_id']}/progress")
            progress = wait_for_test(accepted['progress_url'])
            self.assertEqual((progress['job_id'], progress['status'], progress['stage']),
                             (accepted['job_id'], 'succeeded', 'completed'))
            self.assertEqual((progress['processed_images'], progress['total_images'], progress['skipped_images'],
                              progress['percent'], progress['error']), (4, 4, 1, 100, None))
            self.assertNotEqual(Path(progress['result_path']), destination)
            self.assertEqual(training.read_json(Path(progress['result_path'])), results)
            (source / 'wrong-size.png').unlink()
            (source / 'bad.png').write_bytes(b'bad image')
            code, failed = self.request(async_route, payload)
            self.assertEqual(code, 202)
            failure = wait_for_test(failed['progress_url'])
            self.assertEqual((failure['status'], failure['error']['http_status'], failure['result_path']),
                             ('failed', 422, None))
            self.assertEqual(failure['error']['details'], {'image_name': 'bad.png'})

            code, error = submit()
            self.assertEqual((code, error['details']['image_name']), (422, 'bad.png'))
            self.assertEqual(training.read_json(destination), results)
            Image.new('L', (199, 200)).save(source / 'bad.png')
            with patch.object(main, 'write_json', side_effect=AssertionError('unexpected result file write')):
                self.assertEqual(self.request('/api/testing-jobs/results', payload), (200, results))
            self.assertEqual(self.request('/api/testing-jobs/results', dict(payload, model_id='missing'))[0], 404)
            self.assertEqual(submit(), (200, {'result_path': str(destination)}))
            self.assertEqual(training.read_json(destination), results)
            (source / 'dark.bmp').unlink()
            (source / 'dark2.bmp').unlink()
            self.assertEqual(submit(), (200, {'result_path': str(destination)}))
            self.assertEqual(training.read_json(destination), {bright_id: results[bright_id]})
            with patch.object(main.inference, 'read_json', side_effect=FileNotFoundError):
                code, error = submit()
            self.assertEqual((code, error['details']['dataset_id']), (500, 'sample'))
            self.assertEqual(training.read_json(destination), {bright_id: results[bright_id]})
            (source / '亮.PNG').unlink()
            self.assertEqual(submit(), (200, {'result_path': str(destination)}))
            self.assertEqual(training.read_json(destination), {})
            self.assertEqual(self.request('/api/testing-jobs/results', payload), (200, {}))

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
                    self.assertEqual(set(prediction), {'decision', 'recommended_label', 'confidence'})
                    self.assertIs(type(prediction['decision']), int)
                    self.assertIs(type(prediction['recommended_label']), int)
                    self.assertEqual({prediction['decision'], prediction['recommended_label']},
                                     {int(value) for value in ids.values()})
                    self.assertIs(type(prediction['confidence']), float)
                    self.assertLessEqual(prediction['confidence'], 0.5)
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
        names = ['z', 'A']
        def submit(version, **fields):
            payload = dict(dataset_path=str(source), dataset_id='sample', model_version=version)
            return self.request('/api/training-jobs', {**payload, **fields})

        def result(version, expected_http, expected_code, *, package_suffix='.exe', **fields):
            code, body = submit(version, **fields)
            self.assertEqual(code, 202, body)
            self.assertIsNone(body['error_code'])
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
                exported = root / 'models' / f'sample+{version}{package_suffix}'
                self.assertEqual(progress['model_path'], str(exported))
                self.assertTrue(exported.is_file())
                self.assertNotIn('download_url', progress)
                self.assertNotIn('download_url', state)
                with exported.open('rb') as executable:
                    self.assertEqual(executable.read(2), b'MZ')
                if real and package_suffix == '.exe':
                    self.verify_client(exported, source / 'z' / '0.png', ids)
                self.assertEqual(progress['status'], '训练结束')
                self.assertEqual(progress['current_epoch'], 2)
                self.assertEqual(progress['estimated_remaining_time'], '00:00:00')
                self.assertRegex(progress['previous_epoch_duration'], r'^\d+:\d{2}:\d{2}$')
                if not real:  # A single GPU batch can finish between polls.
                    self.assertIn(2, observed_epochs)
            else:
                self.assertEqual(progress['error_code'], expected_code if expected_code is not None else expected_http)
                self.assertEqual(progress['status'], '失败')
                self.assertIsNone(progress['model_path'])
                self.assertEqual(progress['details'], state['details'])
            return state

        route = '/api/training-jobs'
        for payload, http, expected in [(b'{', 422, 14), (b'\xff', 400, 14), ({}, 422, 15),
                                        (dict(dataset_path=12, dataset_id='a', model_version='v'), 422, 16),
                                        ([], 422, 17)]:
            with self.subTest(payload=payload):
                code, body = self.request(route, payload)
                self.assertEqual((code, body['error_code']), (http, expected))
                self.assertTrue(body['message'])
        _, mixed = self.request(route, dict(dataset_path=12))
        self.assertEqual([e['error_code'] for e in mixed['detail']], [16, 15, 15])
        for fields, expected in [({'dataset_id': '../bad'}, 7), ({'model_version': '..'}, 7),
                                 ({'dataset_path': 'relative'}, 8), ({'dataset_path': str(root)}, 9), ({}, 10)]:
            with self.subTest(fields=fields):
                code, body = submit('invalid', **fields)
                self.assertEqual((code, body['error_code']), (422, expected))
                self.assertTrue(body['message'])
        for content, expected in [(b':A', 11), (b'1:A\n2:A', 12), (b'\xff', 13)]:
            with self.subTest(content=content):
                labels.write_bytes(content)
                code, body = submit('invalid-labels')
                self.assertEqual((code, body['error_code']), (422, expected))
                self.assertTrue(body['message'])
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
        self.assertEqual((body['details']['actual'], body['details']['minimum']), (1, 2))
        self.assertFalse((root / 'artifacts' / 'sample' / 'outputs' / 'few-classes').exists())
        for query, expected in [('dataset_id=other&model_version=few-classes', 404), ('dataset_id=sample', 422)]:
            http, body = self.request('/api/training-jobs/progress?' + query)
            self.assertEqual((http, body['code'], body['error_code']), (202, 202, expected))
        ids = dict(zip(names, ['41', '007']))
        labels.write_text(''.join(f'{ids[name]}:{name}\n' for name in names))
        for name in names:
            (source / name).mkdir(exist_ok=True)
        with main.app.state.lock:
            main.app.state.active_training = True
            main.app.state.active_training_model = 'running-version'
        try:
            code, body = submit('waiting-version')
        finally:
            with main.app.state.lock:
                main.app.state.active_training = False
                main.app.state.active_training_model = None
        self.assertEqual(
            (code, body['error_code'], body['message']),
            (409, 23, '已有训练进程在执行，请等待'),
        )
        self.assertEqual(body['details']['model_version'], 'running-version')
        self.assertFalse((root / 'artifacts' / 'sample' / 'outputs' / 'waiting-version').exists())
        with patch.object(main.app.state.pool, 'submit', side_effect=RuntimeError('queue unavailable')), \
                self.assertLogs(main.__name__, level='ERROR'):
            code, body = submit('few-classes')
        self.assertEqual((code, body['error_code'], body['message']), (500, 18, '训练任务提交失败'))
        self.assertFalse(main.app.state.active_training)
        for category, name in enumerate(names):
            for i in range(6 if name == 'z' else 1):
                Image.new('RGB', (200, 200), (category, i, 0)).save(source / name / f'{i}.png')
        shutil.copyfile(source / 'A/0.png', source / 'A/duplicate.png')
        insufficient = result('few-classes', 422, 4)
        self.assertEqual(insufficient['details'], dict(stage='filtered', actual=1, minimum=2, category='A'))
        for i in range(1, 5):
            Image.new('RGB', (200, 200), (1, i, 0)).save(source / 'A' / f'{i}.png')
        insufficient = result('nine-training', 422, 4)
        self.assertEqual(insufficient['details'], dict(stage='train_split', actual=9, minimum=10, category=None))
        Image.new('RGB', (200, 200), (1, 5, 0)).save(source / 'A/5.png')
        with patch.object(training, 'read_labels', side_effect=[ids, dict(ids, z='new')]):
            result('labels-changed', 409, 19)
        with patch.object(training, 'read_labels', side_effect=[ids, ids, dict(ids, z='new')]):
            result('changed-during-preparation', 409, 21)
        with patch.object(training, 'prepare', side_effect=OSError('preparation failed')):
            result('preparation-error', 500, 22)
        conflict = source / 'A' / 'conflict.png'
        shutil.copyfile(source / 'z' / '0.png', conflict)
        nested_conflict = source / 'z' / 'nested' / 'Second.PNG'
        nested_conflict.parent.mkdir()
        shutil.copyfile(source / 'A' / '1.png', nested_conflict)
        state = result('cross-class', 409, 1)
        details = state['details']
        self.assertEqual(details['count'], 2)
        self.assertCountEqual(details['groups'], [
            {'A': ['A/conflict.png'], 'z': ['z/0.png']},
            {'A': ['A/1.png'], 'z': ['z/nested/Second.PNG']},
        ])
        self.assertEqual(details['first_group'], details['groups'][0])
        self.assertEqual(training.read_json(root / details['report']), details['groups'])
        self.assertTrue(conflict.is_file())
        self.assertTrue(nested_conflict.is_file())
        conflict.unlink()
        nested_conflict.unlink()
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
        def mock_package(checkpoint, mapping, destination, package_format):
            expected_format = 'gold-installer' if destination.name.endswith('-gold-setup.exe') else 'exe'
            self.assertEqual(package_format, expected_format)
            destination.parent.mkdir(exist_ok=True)
            destination.write_bytes(b'MZ-test')
            return str(destination)
        with patch.object(main, 'TRAINING_PACKAGE_FORMAT', 'exe'), \
                patch.object(main, 'build_package', main.build_package if real else mock_package), \
                patch.object(training.pipeline, 'EPOCHS', 2), \
                patch.object(training, 'train', training.train if real else finish):
            state = result('success', 200, None)
        with patch.object(main, 'build_package', mock_package), patch.object(training, 'train', finish):
            result('gold-installer', 200, None, package_suffix='-gold-setup.exe')
        self.assertEqual(state['split_counts'], {'train': 10, 'val': 2})
        self.assertTrue((root / state['checkpoint']).is_file())
        manifest = training.read_json(root / 'artifacts' / 'sample' / 'dataset.json')
        self.assertEqual(manifest, {'dataset_id': 'sample', 'source_path': str(source.resolve())})
        self.verify_batch_testing(root, state['classes'])
        with patch.object(main, 'TRAINING_PACKAGE_FORMAT', 'installer'), \
                patch.object(training, 'train', finish), \
                patch.object(main, 'build_package', side_effect=PermissionError('packaging denied')):
            result('export-failure', 500, 2)
        self.assertFalse((root / 'models' / 'sample+export-failure-setup.exe').exists())
        code, body = submit('success')
        self.assertEqual((code, body['error_code'], body['message']), (409, 6, '模型版本号已使用'))
        labels.write_text(labels.read_text().replace('007:', '999:'))
        with patch.object(main, 'TRAINING_PACKAGE_FORMAT', 'exe'), \
                patch.object(training, 'train', finish), patch.object(main, 'build_package', mock_package):
            changed = result('changed', 200, None)
        self.assertEqual(changed['classes'][0]['source_id'], '999')
        previous_classes = main.resolve_test_model('success')[1]
        self.assertEqual([row['source_id'] for row in previous_classes], ['007', '41'])
        other_source = root / 'other-raw'
        shutil.copytree(source, other_source)
        result('different-path', 409, 20, dataset_path=str(other_source))
