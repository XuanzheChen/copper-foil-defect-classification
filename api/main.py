"""Start with python -m uvicorn api.main:app from the project root."""
import logging
import os
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath
from typing import Literal
from urllib.parse import urlencode
from uuid import UUID, uuid4

from fastapi import APIRouter, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from filelock import FileLock
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from .packaging import build_package, package_destination
from . import inference, training
from .training import Problem, read_json, write_json
from .testing_jobs import TestingJobs, TestingProgress, TestingSubmission

ARTIFACTS = training.PROJECT / 'artifacts'
MODELS = Path(r'D:\mulu\ai-training\models')
TRAINING_PACKAGE_FORMAT = 'gold-installer'
TEST_RESULTS = Path(r'D:\mulu\ai-testing')
PROGRESS_ROUTE = '/api/training-jobs/progress'


class TrainingRequest(BaseModel):
    dataset_path: str
    dataset_id: str
    model_version: str


class TrainingError(BaseModel):
    error_code: int
    message: str
    details: dict


class TrainingSubmissionRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def submit(request: Request):
            try:
                return await handle(request)
            except RequestValidationError as exc:
                reasons = {
                    'json_invalid': (14, '请求体不是有效的 JSON'),
                    'missing': (15, '缺少必填请求字段'),
                    'string_type': (16, '请求字段必须是字符串'),
                }
                detail = []
                for error in exc.errors():
                    code, message = reasons.get(error['type'], (17, '请求体必须是 JSON 对象'))
                    detail.append(dict(loc=error['loc'], type=error['type'], msg=error['msg'],
                                       error_code=code, message=message))
                first = detail[0]
                return JSONResponse(dict(error_code=first['error_code'], message=first['message'],
                                         details={'errors': detail}, detail=detail), status_code=422)
            except HTTPException as exc:
                if exc.status_code == 400:
                    raise Problem(400, '请求体不是有效的 JSON', 14) from exc
                raise
            except Problem:
                raise
            except Exception:
                logging.getLogger(__name__).exception('Failed to submit training job')
                raise Problem(500, '训练任务提交失败', 18)

        return submit


class TestingRequest(BaseModel, extra='forbid'):
    dataset_path: str
    model_id: str


class SelectedTestingRequest(TestingRequest):
    image_names: list[str]


class TestingResult(BaseModel):
    result_path: str


class PredictedSample(BaseModel):
    image_name: str
    confidence: float
    second_label: str
    second_name: str
    second_confidence: float


class ClassPredictions(BaseModel):
    class_name: str
    samples: list[PredictedSample]


class TrainingProgress(BaseModel):
    code: Literal[202] = 202
    status: Literal['查重', '筛选', '训练中', '打包中', '训练结束', '失败']
    current_epoch: int = 0
    previous_epoch_duration: str = 'NAN'
    estimated_remaining_time: str = '00:00:00'
    error_code: int | None = None
    model_path: str | None = None
    message: str | None = None
    details: dict | None = None


def duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}'


def progress_url(dataset_id, model_version):
    query = urlencode({'dataset_id': dataset_id, 'model_version': model_version})
    return f'/api/training-jobs/progress?{query}'


def validate_name(value, *, error_code=None):
    if (not re.fullmatch(r'[\w-][\w. -]{0,119}', value) or value.endswith(('.', ' '))
            or PureWindowsPath(value).is_reserved()):
        raise Problem(422, '标识必须是有效的单个文件名或目录名', error_code, value=value)


def run_job(job, source, expected_labels, dataset, output):
    def update(status, http_status, **fields):
        job.update(status=status, http_status=http_status, **fields)
        with app.state.lock:
            write_json(output / 'job.json', job)

    def relative(path):
        return path.relative_to(ARTIFACTS.parent).as_posix()

    elapsed = 0.0

    def on_epoch(epoch, seconds=None):
        nonlocal elapsed
        if seconds is None:
            update('training', 202, current_epoch=epoch, epoch_started=time.monotonic())
        else:
            elapsed += seconds
            update('training', 202, current_epoch=epoch, epoch_started=None, previous_seconds=seconds,
                   remaining_seconds=elapsed / epoch * (job['total_epochs'] - epoch))

    try:
        update('preparing', 202)
        if training.read_labels(source) != expected_labels:
            raise Problem(409, '提交后标签已变更，请重新提交', 19)
        totals = training.prepare(source, dataset, output, expected_labels,
                                  lambda: update('preparing', 202, phase='筛选'))
        update('training', 202, phase='训练中', split_counts=totals)
        training.train(dataset, output, totals, len(expected_labels), on_epoch)
        checkpoint = output / 'checkpoint-best.pth'
        mapping = dataset / 'labels' / 'class_mapping.json'
        if not checkpoint.is_file():
            raise RuntimeError('训练未生成最佳权重')
        classes = read_json(mapping)
        model_mapping = output / 'class_mapping.json'
        write_json(model_mapping, classes)
        update('packaging', 202, phase='打包中', remaining_seconds=0, epoch_started=None)
        package_name = f"{job['dataset_id']}+{job['model_version']}"
        package_format = TRAINING_PACKAGE_FORMAT
        destination = package_destination(MODELS, package_name, package_format)
        model_path = build_package(checkpoint, mapping, destination, package_format)
        update('succeeded', 200, model_path=model_path, checkpoint=relative(checkpoint),
               class_mapping=relative(model_mapping),
               class_labels=relative(mapping.with_name('class_labels_csd.txt')), classes=classes)
    except training.pipeline.InsufficientSamples as exc:
        code = 3 if exc.details['stage'] == 'classes' else 4
        update('failed', 422, error_code=code, message=str(exc), details=exc.details)
    except Problem as exc:
        status = 'needs_review' if exc.payload['error_code'] == 1 else 'failed'
        update(status, exc.http_status, **exc.payload)
    except Exception as exc:
        stage = job['status']
        with (output / 'console.log').open('a', encoding='utf-8') as log:
            traceback.print_exc(file=log)
        update('failed', 500, error_code=2 if stage in ('training', 'packaging') else 22, message=str(exc),
               details=dict(stage=stage, log=relative(output / 'console.log')))
    finally:
        with app.state.lock:
            app.state.active_training = False
            app.state.active_training_model = None


@asynccontextmanager
async def lifespan(app):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ARTIFACTS / '.service.lock'), timeout=0), ThreadPoolExecutor(max_workers=1) as pool:
        app.state.pool = pool
        app.state.lock = threading.Lock()
        app.state.jobs = {}
        app.state.versions = {}
        app.state.active_training = False
        app.state.active_training_model = None
        for path in ARTIFACTS.glob('*/outputs/*/job.json'):
            job = read_json(path)
            if job['http_status'] == 202:
                job.update(status='failed', http_status=500, error_code=2, message='服务中断，任务未完成')
                write_json(path, job)
            app.state.jobs[job['job_id']] = path
            app.state.versions[job['model_version'].casefold()] = path
        with ThreadPoolExecutor(max_workers=1) as testing_pool:
            app.state.testing_jobs = TestingJobs(ARTIFACTS / '.testing-jobs', testing_pool)
            yield


app = FastAPI(title='铜箔缺陷训练与批量测试接口', lifespan=lifespan)
origins = [s.strip() for s in os.getenv('COPPER_FRONTEND_ORIGINS', '').split(',') if s.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins,
                   allow_origin_regex=r'https?://(localhost|127\.0\.0\.1)(:\d+)?',
                   allow_methods=['GET', 'POST'], allow_headers=['Content-Type'])


@app.exception_handler(Problem)
async def problem_response(request: Request, exc: Problem):
    if request.url.path == PROGRESS_ROUTE:
        return progress_error(exc.http_status, exc.payload['message'], exc.payload['details'])
    return JSONResponse(exc.payload, status_code=exc.http_status)


def progress_error(code, message, details=None):
    result = TrainingProgress(status='失败', error_code=code, message=message, details=details)
    return JSONResponse(result.model_dump(), status_code=202, headers={'Cache-Control': 'no-store'})


@app.exception_handler(RequestValidationError)
async def validation_response(request: Request, exc: RequestValidationError):
    if request.url.path == PROGRESS_ROUTE:
        return progress_error(422, '查询参数无效', {'fields': [error['loc'][-1] for error in exc.errors()]})
    return await request_validation_exception_handler(request, exc)


training_submission = APIRouter(route_class=TrainingSubmissionRoute)


@training_submission.post('/api/training-jobs', status_code=202,
                          responses={s: {'model': TrainingError} for s in (400, 409, 422, 500)})
def start_training(body: TrainingRequest):
    validate_name(body.dataset_id, error_code=7)
    validate_name(body.model_version, error_code=7)
    with app.state.lock:
        if app.state.active_training:
            raise Problem(409, '已有训练进程在执行，请等待', 23,
                          model_version=app.state.active_training_model)
    source = Path(body.dataset_path)
    if not source.is_absolute() or not source.is_dir():
        raise Problem(422, 'dataset_path 必须是服务可读取的绝对目录路径', 8)
    source = source.resolve()
    if source.is_relative_to(ARTIFACTS) or ARTIFACTS.is_relative_to(source):
        raise Problem(422, '样本集与 artifacts 必须位于独立目录', 9)
    try:
        labels = training.read_labels(source)
        minimum = training.pipeline.MIN_CLASSES
        if len(labels) < minimum:
            raise Problem(422, f'至少需要 {minimum} 个类别子目录（实际 {len(labels)} 个）',
                          code=3, stage='classes', actual=len(labels), minimum=minimum, category=None)
    except (OSError, UnicodeError) as exc:
        raise Problem(422, '无法读取样本集或 UTF-8 标签文件', 13, reason=str(exc)) from exc
    dataset = ARTIFACTS / body.dataset_id
    output = dataset / 'outputs' / body.model_version
    with app.state.lock:
        if app.state.active_training:
            raise Problem(409, '已有训练进程在执行，请等待', 23,
                          model_version=app.state.active_training_model)
        if body.model_version.casefold() in app.state.versions or output.exists():
            raise Problem(409, '模型版本号已使用', 6, model_version=body.model_version)
        output.mkdir(parents=True)
        job_id = uuid4().hex
        job = dict(job_id=job_id, dataset_id=body.dataset_id, model_version=body.model_version,
                   status='queued', http_status=202, error_code=None, status_url=f'/api/training-jobs/{job_id}',
                   progress_url=progress_url(body.dataset_id, body.model_version), total_epochs=training.pipeline.EPOCHS)
        path = output / 'job.json'
        try:
            write_json(path, job)
            app.state.active_training = True
            app.state.active_training_model = body.model_version
            app.state.pool.submit(run_job, job.copy(), source, labels, dataset, output)
        except Exception:
            app.state.active_training = False
            app.state.active_training_model = None
            path.unlink(missing_ok=True)
            output.rmdir()
            raise
        app.state.jobs[job_id] = path
        app.state.versions[body.model_version.casefold()] = path
    return JSONResponse(job, status_code=202, headers={'Location': job['status_url']})


app.include_router(training_submission)


def resolve_test_model(model_id):
    validate_name(model_id)
    with app.state.lock:
        job_path = app.state.versions.get(model_id.casefold())
        if job_path is None:
            raise Problem(404, '找不到模型', model_id=model_id)
        job = read_json(job_path)
    if job['status'] != 'succeeded':
        raise Problem(409, '模型训练尚未成功', model_id=model_id, status=job['status'])
    checkpoint = job_path.with_name('checkpoint-best.pth')
    if not checkpoint.is_file():
        raise Problem(500, '模型缺少推理权重', model_id=model_id)
    model_mapping = job_path.with_name('class_mapping.json')
    if model_mapping.is_file():
        classes = inference.read_class_mapping(model_mapping, job['dataset_id'])
    else:
        classes = job.get('classes') or inference.read_dataset_classes(ARTIFACTS / job['dataset_id'])
    return checkpoint, classes


def test_directory(body):
    source = Path(body.dataset_path)
    if not source.is_absolute() or not source.is_dir():
        raise Problem(422, 'dataset_path 必须是服务可读取的绝对目录路径')
    return source.resolve()


def predict_test_directory(body: TestingRequest):
    source = test_directory(body)
    checkpoint, classes = resolve_test_model(body.model_id)
    return source, inference.predict_directory(source, checkpoint, classes)


@app.post('/api/testing-jobs/results', response_model=dict[str, ClassPredictions], summary='批量测试并直接返回分类结果')
def batch_test_results(body: TestingRequest):
    _, predictions = predict_test_directory(body)
    return predictions


@app.post('/api/testing-jobs/selected-results', response_model=dict[str, ClassPredictions],
          summary='按图片名筛选并直接返回推理结果')
def selected_test_results(body: SelectedTestingRequest):
    source = test_directory(body)
    names = body.image_names
    if (not names or len(names) != len(set(names)) or any(
            not name or name in ('.', '..') or '\0' in name
            or Path(name).name != name or PureWindowsPath(name).name != name
            for name in names)):
        raise Problem(422, '图片名列表不能为空，且必须是互不重复的单层文件名', 30)

    paths = []
    missing = []
    for name in names:
        path = source / name
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(source) or not resolved.is_file():
                missing.append(name)
            else:
                paths.append(resolved)
        except (OSError, RuntimeError):
            missing.append(name)
    if missing:
        raise Problem(422, '测试集目录缺少指定图片', 31, missing_images=missing)

    unsupported = [path.name for path in paths if path.suffix.lower() not in training.pipeline.IMAGE_EXTENSIONS]
    if unsupported:
        raise Problem(422, '指定文件不是支持的图片格式', 32, unsupported_images=unsupported)

    checkpoint, classes = resolve_test_model(body.model_id)
    return inference.predict_images(paths, checkpoint, classes)


@app.get('/api/testing-jobs/{job_id}/progress', response_model=TestingProgress, summary='查询整集测试进度')
def testing_progress(job_id: UUID, response: Response):
    response.headers['Cache-Control'] = 'no-store'
    return app.state.testing_jobs.get(job_id)


@app.post('/api/testing-jobs', response_model=TestingResult, summary='批量测试无标签图片',
          responses={202: {'model': TestingSubmission, 'description': '已受理异步测试'}})
def batch_test(body: TestingRequest, asynchronous: bool = Query(False, alias='async')):
    if asynchronous:
        source = test_directory(body)
        checkpoint, classes = resolve_test_model(body.model_id)
        accepted = app.state.testing_jobs.submit(source, checkpoint, classes, TEST_RESULTS)
        return JSONResponse(accepted.model_dump(), status_code=202, headers={'Location': accepted.progress_url})
    source, predictions = predict_test_directory(body)
    destination = TEST_RESULTS / f'{source.name or "root"}+{body.model_id}.json'
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, predictions)
    except OSError as exc:
        raise Problem(500, '无法写入测试结果文件', result_path=str(destination)) from exc
    return TestingResult(result_path=str(destination))


def load_job(job_id):
    with app.state.lock:
        path = app.state.jobs.get(job_id)
        if path is None:
            raise Problem(404, '找不到训练任务')
        return read_json(path)


@app.get(PROGRESS_ROUTE, response_model=TrainingProgress, status_code=202)
def training_progress(dataset_id: str, model_version: str, response: Response):
    response.headers['Cache-Control'] = 'no-store'
    validate_name(dataset_id)
    validate_name(model_version)
    path = ARTIFACTS / dataset_id / 'outputs' / model_version / 'job.json'
    with app.state.lock:
        if not path.is_file():
            raise Problem(404, '找不到训练任务')
        try:
            job = read_json(path)
        except (OSError, ValueError) as exc:
            return progress_error(500, f'无法读取任务记录：{exc}')
    if (job['dataset_id'], job['model_version']) != (dataset_id, model_version):
        raise Problem(404, '找不到训练任务')
    code = job['http_status']
    epoch = job.get('current_epoch', 0)
    remaining = job.get('remaining_seconds', 7200)
    previous = job.get('previous_seconds')
    phase = job.get('phase', '查重')
    if code >= 400:
        return TrainingProgress(status='失败', current_epoch=epoch,
                                previous_epoch_duration='NAN' if previous is None else duration(previous),
                                error_code=job['error_code'] if job.get('error_code') is not None else code,
                                message=job.get('message'), details=job.get('details'))
    if code == 200:
        phase, remaining = '训练结束', 0
        if 'total_epochs' not in job:
            # Jobs completed by the old API have zero-based epoch numbers in log.txt.
            log = path.with_name('log.txt')
            if log.is_file():
                import json
                with log.open(encoding='utf-8') as records:
                    for line in records:
                        if line.strip():
                            epoch = json.loads(line)['epoch'] + 1
    elif previous is not None and job.get('epoch_started') is not None:
        remaining -= time.monotonic() - job['epoch_started']
    progress = TrainingProgress(status=phase, current_epoch=epoch,
                                previous_epoch_duration='NAN' if previous is None else duration(previous),
                                estimated_remaining_time=duration(remaining), model_path=job.get('model_path'))
    return progress


@app.get('/api/training-jobs/{job_id}')
def training_status(job_id: str):
    job = load_job(job_id)
    job.pop('download_url', None)  # Older job records included a download link.
    job['progress_url'] = progress_url(job['dataset_id'], job['model_version'])
    return JSONResponse(job, status_code=job['http_status'], headers={'Cache-Control': 'no-store'})
