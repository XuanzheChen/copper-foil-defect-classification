"""Persist progress and results for asynchronous whole-directory inference."""
import logging
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, computed_field

from . import inference
from .training import Problem, read_json, write_json


class TestingSubmission(BaseModel):
    job_id: str
    progress_url: str


class TestingFailure(BaseModel):
    http_status: int
    message: str
    details: dict


class TestingProgress(BaseModel):
    job_id: str
    status: Literal['queued', 'running', 'succeeded', 'failed'] = 'queued'
    stage: Literal['queued', 'scanning', 'loading_model', 'inference', 'writing_results',
                   'completed', 'failed'] = 'queued'
    total_images: int | None = None
    processed_images: int = 0
    skipped_images: int = 0
    result_path: str | None = None
    error: TestingFailure | None = None

    @computed_field
    @property
    def percent(self) -> float | None:
        if self.total_images is None:
            return None
        return round(100 * self.processed_images / self.total_images, 2)


class TestingJobs:
    def __init__(self, directory, pool):
        self.directory = directory
        self.pool = pool
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in self.directory.glob('*.json'):
            job = TestingProgress(**read_json(path))
            if job.status in ('queued', 'running'):
                self.fail(job, Problem(500, '服务中断，测试任务未完成'))

    def save(self, job):
        write_json(self.directory / f'{job.job_id}.json', job.model_dump(exclude={'percent'}))

    def get(self, job_id):
        try:
            return TestingProgress(**read_json(self.directory / f'{job_id.hex}.json'))
        except FileNotFoundError as exc:
            raise Problem(404, '找不到测试任务', job_id=job_id.hex) from exc

    def submit(self, source, checkpoint, classes, result_dir):
        job = TestingProgress(job_id=uuid4().hex)
        self.save(job)
        try:
            self.pool.submit(self.run, job, source, checkpoint, classes, result_dir)
        except RuntimeError as exc:
            error = Problem(503, '测试服务正在关闭，请稍后重试')
            self.fail(job, error)
            raise error from exc
        return TestingSubmission(job_id=job.job_id, progress_url=f'/api/testing-jobs/{job.job_id}/progress')

    def fail(self, job, exc):
        job.error = TestingFailure(http_status=exc.http_status, message=str(exc), details=exc.payload['details'])
        job.status = job.stage = 'failed'
        self.save(job)

    def run(self, job, source, checkpoint, classes, result_dir):
        def on_batch(processed, skipped):
            job.stage = 'inference'
            job.processed_images = processed
            job.skipped_images = skipped
            self.save(job)

        try:
            job.status, job.stage = 'running', 'scanning'
            self.save(job)
            paths = inference.directory_images(source)
            job.total_images = len(paths)
            job.stage = 'loading_model'
            self.save(job)
            predictions = inference.predict_images(paths, checkpoint, classes, on_batch=on_batch)
            job.stage = 'writing_results'
            self.save(job)
            destination = result_dir / 'jobs' / f'{job.job_id}.json'
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_json(destination, predictions)
            job.result_path = str(destination)
            job.status, job.stage = 'succeeded', 'completed'
            self.save(job)
        except Problem as exc:
            self.fail(job, exc)
        except Exception:
            logging.getLogger(__name__).exception('Batch test %s failed at %s', job.job_id, job.stage)
            self.fail(job, Problem(500, '批量测试任务执行失败', stage=job.stage))
