#!/usr/bin/env python3
"""HTTP inference service for single copper-foil defect images.

The service accepts the raw image bytes in the POST body at ``/classify``.
It intentionally does not accept multipart forms, paths, JSON, or base64.
"""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT_STARTED_AT = time.perf_counter()
IMPORT_TIMINGS = []
EARLY_LOG_PATH = os.environ.get("COPPER_STARTUP_LOG")


def append_startup_trace(message):
    if not EARLY_LOG_PATH:
        return
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        with Path(EARLY_LOG_PATH).open("a", encoding="utf-8") as log_file:
            log_file.write(f"{timestamp} INFO startup trace={message}\n")
    except OSError:
        pass

append_startup_trace("api_server_started")
import_started_at = time.perf_counter()
append_startup_trace("import_numpy_started")
import numpy as np
IMPORT_TIMINGS.append(("import_numpy", time.perf_counter() - import_started_at))
append_startup_trace(f"import_numpy_finished elapsed_seconds={IMPORT_TIMINGS[-1][1]:.3f}")

import_started_at = time.perf_counter()
append_startup_trace("import_pillow_started")
from PIL import Image, UnidentifiedImageError
IMPORT_TIMINGS.append(("import_pillow", time.perf_counter() - import_started_at))
append_startup_trace(f"import_pillow_finished elapsed_seconds={IMPORT_TIMINGS[-1][1]:.3f}")

import_started_at = time.perf_counter()
append_startup_trace("import_onnxruntime_started")
import onnxruntime as ort
IMPORT_TIMINGS.append(("import_onnxruntime", time.perf_counter() - import_started_at))
append_startup_trace(f"import_onnxruntime_finished elapsed_seconds={IMPORT_TIMINGS[-1][1]:.3f}")


APP_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
DLL_DIRECTORY_HANDLES = []


def add_torch_cuda_dll_directory():
    """Reuse CUDA/cuDNN DLLs from the site's Python 3.10 without importing torch."""
    if os.name != "nt":
        return None
    probe = (
        "import importlib.util,sys; "
        "sys.exit(2) if sys.version_info[:2] != (3,10) else None; "
        "s=importlib.util.find_spec('torch'); "
        "print(s.submodule_search_locations[0] if s and s.submodule_search_locations else '')"
    )
    for command in (["py", "-3.10", "-c", probe], ["python", "-c", probe]):
        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            continue
        dll_dir = Path(result.stdout.strip()) / "lib"
        if dll_dir.is_dir():
            os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(dll_dir)))
            return dll_dir
    return None


WEB_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>铜箔瑕疵分类</title>
  <style>
    :root { color-scheme: light; font-family: system-ui, -apple-system, "Microsoft YaHei", sans-serif; }
    body { margin: 0; background: #f3f5f7; color: #18212b; }
    main { width: min(760px, calc(100% - 32px)); margin: 40px auto; }
    h1 { margin: 0 0 8px; font-size: 28px; }
    .subtle { color: #627181; margin: 0 0 24px; }
    .panel { background: white; border: 1px solid #d9e0e7; border-radius: 8px; padding: 24px; box-shadow: 0 4px 16px #18212b12; }
    .drop { display: grid; place-items: center; min-height: 180px; border: 2px dashed #b8c4cf; border-radius: 8px; background: #fafbfd; cursor: pointer; text-align: center; }
    .drop:hover, .drop:focus-within { border-color: #2b6cb0; background: #f2f7fc; }
    input { position: absolute; width: 1px; height: 1px; opacity: 0; }
    .hint { color: #627181; }
    img { display: none; max-width: 100%; max-height: 360px; margin: 20px auto 0; border: 1px solid #d9e0e7; image-rendering: auto; }
    button { margin-top: 20px; width: 100%; padding: 12px 16px; border: 0; border-radius: 6px; background: #1769aa; color: white; font-size: 16px; cursor: pointer; }
    button:disabled { background: #a9b5c0; cursor: wait; }
    #message { min-height: 24px; margin-top: 16px; color: #627181; }
    .result { display: none; margin-top: 20px; padding: 18px; border-left: 4px solid #1769aa; background: #f2f7fc; }
    .result strong { font-size: 24px; }
    .result dl { display: grid; grid-template-columns: 150px 1fr; gap: 8px 12px; margin: 12px 0 0; }
    .result dt { color: #627181; }
    @media (max-width: 520px) { main { margin: 20px auto; } .panel { padding: 16px; } .result dl { grid-template-columns: 1fr; gap: 2px; } }
  </style>
</head>
<body>
  <main>
    <h1>铜箔瑕疵分类</h1>
    <p class="subtle">选择一张 200×200 图片，系统会自动识别瑕疵类别。</p>
    <section class="panel">
      <label class="drop" for="file">
        <span><b>选择图片</b><br><span class="hint">支持 PNG、JPEG、BMP、TIFF，原始尺寸必须为 200×200</span></span>
        <input id="file" type="file" accept="image/png,image/jpeg,image/bmp,image/tiff,image/*">
      </label>
      <img id="preview" alt="待分类图片预览">
      <button id="classify" type="button" disabled>开始分类</button>
      <div id="message" role="status"></div>
      <div id="result" class="result">
        <strong id="decisionName"></strong>
        <dl>
          <dt>分类编号</dt><dd id="decisionId"></dd>
          <dt>推荐类别</dt><dd id="recommendedName"></dd>
          <dt>推荐类别编号</dt><dd id="recommendedId"></dd>
          <dt>推荐类别置信度</dt><dd id="confidence"></dd>
        </dl>
      </div>
    </section>
  </main>
  <script>
    const classes = __CLASS_MAP__;
    const fileInput = document.getElementById('file');
    const preview = document.getElementById('preview');
    const classify = document.getElementById('classify');
    const message = document.getElementById('message');
    const result = document.getElementById('result');
    let selectedFile = null;
    fileInput.addEventListener('change', () => {
      selectedFile = fileInput.files[0] || null;
      result.style.display = 'none';
      if (!selectedFile) { preview.style.display = 'none'; classify.disabled = true; message.textContent = ''; return; }
      preview.src = URL.createObjectURL(selectedFile);
      preview.style.display = 'block';
      classify.disabled = false;
      message.textContent = selectedFile.name;
    });
    classify.addEventListener('click', async () => {
      if (!selectedFile) return;
      classify.disabled = true; result.style.display = 'none'; message.textContent = '正在分类，请稍候...';
      try {
        const response = await fetch('/classify', { method: 'POST', headers: {'Content-Type': selectedFile.type || 'application/octet-stream'}, body: selectedFile });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || '分类失败');
        const decision = classes[data.decision];
        const recommended = classes[data.recommended_label];
        document.getElementById('decisionName').textContent = decision.class_name;
        document.getElementById('decisionId').textContent = decision.source_id;
        document.getElementById('recommendedName').textContent = recommended.class_name;
        document.getElementById('recommendedId').textContent = recommended.source_id;
        document.getElementById('confidence').textContent = Number(data.confidence).toFixed(4);
        result.style.display = 'block'; message.textContent = '分类完成';
      } catch (error) { message.textContent = error.message || '分类失败'; }
      finally { classify.disabled = false; }
    });
  </script>
</body>
</html>
"""


class Classifier:
    def __init__(self, checkpoint, labels_path, device):
        phase_started_at = time.perf_counter()
        classes = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        if [row['train_index'] for row in classes] != list(range(len(classes))):
            raise ValueError('Invalid class mapping order')
        self.class_ids = [int(row['source_id']) for row in classes]
        classes_by_id = dict(zip(self.class_ids, classes))
        if len(classes_by_id) != len(classes):
            raise ValueError('Class IDs must be unique as integers')
        # Escape '<' so a label containing </script> remains plain text inside the page.
        page_mapping = json.dumps(classes_by_id, ensure_ascii=True).replace('<', r'\u003c')
        self.web_page = WEB_PAGE.replace('__CLASS_MAP__', page_mapping).encode('utf-8')
        logging.info(
            "startup phase=load_labels elapsed_seconds=%.3f",
            time.perf_counter() - phase_started_at,
        )

        if device == "auto":
            ort.set_default_logger_severity(4)
            messages = StringIO()
            try:
                with redirect_stdout(messages):
                    self.open_session(checkpoint, "cuda", warmup=True)
            except Exception as exc:
                logging.warning("CUDA startup failed; trying CPU: %s", exc)
                self.open_session(checkpoint, "cpu", warmup=True)
            finally:
                if messages.getvalue().strip():
                    logging.info("ONNX Runtime: %s", messages.getvalue().strip())
        else:
            self.open_session(checkpoint, device)
        model_output = self.session.get_outputs()[0]
        output_classes = model_output.shape[-1] if model_output.shape else None
        if isinstance(output_classes, int) and output_classes != len(self.class_ids):
            raise ValueError(f"model outputs {output_classes} classes, but {len(self.class_ids)} are defined")
        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        self.lock = threading.Lock()

    def open_session(self, checkpoint, device, warmup=False):
        phase_started_at = time.perf_counter()
        cuda_dll_dir = add_torch_cuda_dll_directory() if device == "cuda" else None
        available_providers = ort.get_available_providers()
        if device == "cuda":
            if "CUDAExecutionProvider" not in available_providers:
                raise RuntimeError(
                    "CUDAExecutionProvider is unavailable; available providers: "
                    + ", ".join(available_providers)
                )
            providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        logging.info(
            "startup phase=check_device elapsed_seconds=%.3f device=%s available_providers=%s cuda_dll_dir=%s",
            time.perf_counter() - phase_started_at,
            device,
            available_providers,
            cuda_dll_dir,
        )

        phase_started_at = time.perf_counter()
        options = ort.SessionOptions()
        if warmup:
            options.log_severity_level = 4
        session = ort.InferenceSession(str(checkpoint), sess_options=options, providers=providers)
        active_providers = session.get_providers()
        if device == "cuda" and (not active_providers or active_providers[0] != "CUDAExecutionProvider"):
            raise RuntimeError("ONNX model did not activate CUDAExecutionProvider")
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        if warmup:
            session.disable_fallback()
            session.run([output_name], {input_name: np.zeros((1, 3, 200, 200), dtype=np.float32)})
        self.session = session
        self.device = device
        self.input_name = input_name
        self.output_name = output_name
        logging.info(
            "startup phase=create_onnx_session elapsed_seconds=%.3f active_providers=%s",
            time.perf_counter() - phase_started_at,
            active_providers,
        )

    def predict(self, image_bytes):
        try:
            from io import BytesIO

            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
                if image.size != (200, 200):
                    raise ValueError(f"image must be exactly 200x200 pixels, got {image.size}")
                gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
                tensor = np.stack((gray, gray, gray), axis=0)
                tensor = ((tensor - self.mean) / self.std)[None, ...]
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("request body is not a readable image") from exc

        # A lock keeps concurrent requests from competing for the same model
        # context on constrained devices while still allowing threaded HTTP I/O.
        with self.lock:
            model_started_at = datetime.now(timezone.utc)
            model_started_clock = time.perf_counter()
            output = self.session.run([self.output_name], {self.input_name: tensor})[0]
            model_elapsed_ms = (time.perf_counter() - model_started_clock) * 1000
            model_finished_at = datetime.now(timezone.utc)
            logits = output[0]
            shifted = logits - np.max(logits)
            probabilities = np.exp(shifted)
            probabilities = (probabilities / probabilities.sum()).tolist()
            logging.info(
                "model inference start=%s finish=%s elapsed_ms=%.2f batch_size=1",
                model_started_at.isoformat(timespec="milliseconds"),
                model_finished_at.isoformat(timespec="milliseconds"),
                model_elapsed_ms,
            )

        # 按 probabilities 的值从大到小，返回下标排序后的列表
        ranked = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)
        return {
            "decision": self.class_ids[ranked[0]],
            "recommended_label": self.class_ids[ranked[1]],
            "confidence": float(probabilities[ranked[1]]),
        }


class RequestHandler(BaseHTTPRequestHandler):
    classifier = None
    max_body_bytes = 20 * 1024 * 1024

    def _json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/classify":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if length <= 0:
            self._json(400, {"error": "Content-Length must be a positive integer"})
            return
        if length > self.max_body_bytes:
            self._json(413, {"error": "image body is too large"})
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
        if not (content_type == "application/octet-stream" or content_type.startswith("image/")):
            self._json(415, {"error": "Content-Type must be application/octet-stream or image/*"})
            return
        try:
            result = self.classifier.predict(self.rfile.read(length))
        except ValueError as exc:
            self._json(406, {"error": str(exc)})
            return
        except Exception:
            logging.exception("inference failed")
            self._json(500, {"error": "inference failed"})
            return
        self._json(200, result)

    def do_GET(self):
        if self.path == "/":
            data = self.classifier.web_page
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/health":
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": "not found"})

    def log_message(self, fmt, *args):
        logging.info("%s - %s", self.address_string(), fmt % args)


def main(default_device="cpu"):
    main_started_at = time.perf_counter()
    parser = argparse.ArgumentParser(description="Copper-foil defect classification HTTP service")
    parser.add_argument("--checkpoint", default=str(APP_ROOT / "weights" / "copper_classifier.onnx"))
    parser.add_argument("--class-labels", default=str(APP_ROOT / "configs" / "class_mapping.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=default_device)
    default_log_path = (
        Path(sys.executable).resolve().with_name("api_server.log")
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().with_name("api_server.log")
    )
    parser.add_argument("--log-file", default=str(default_log_path))
    parser.add_argument(
        "--open-browser",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="open the local web page after startup (use --no-open-browser to disable)",
    )
    args = parser.parse_args()
    log_path = Path(args.log_file).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            RotatingFileHandler(
                log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
        ],
    )
    logging.info("writing logs to %s", log_path)
    for phase_name, elapsed_seconds in IMPORT_TIMINGS:
        logging.info(
            "startup phase=%s elapsed_seconds=%.3f",
            phase_name,
            elapsed_seconds,
        )
    logging.info(
        "startup phase=stdlib_and_module_setup elapsed_seconds=%.3f",
        time.perf_counter() - SCRIPT_STARTED_AT - sum(value for _, value in IMPORT_TIMINGS),
    )
    logging.info(
        "startup phase=argument_and_logging_setup elapsed_seconds=%.3f",
        time.perf_counter() - main_started_at,
    )
    classifier = Classifier(args.checkpoint, args.class_labels, args.device)
    RequestHandler.classifier = classifier

    phase_started_at = time.perf_counter()
    server = ThreadingHTTPServer((args.host, args.port), RequestHandler)
    logging.info(
        "startup phase=create_http_server elapsed_seconds=%.3f",
        time.perf_counter() - phase_started_at,
    )
    url = f"http://{args.host}:{args.port}/"
    logging.info("listening on %s (device=%s)", url, classifier.device)
    try:
        launch_started_ns = int(os.environ["COPPER_LAUNCH_STARTED_NS"])
        startup_elapsed_seconds = (time.time_ns() - launch_started_ns) / 1_000_000_000
    except (KeyError, ValueError):
        startup_elapsed_seconds = time.perf_counter() - SCRIPT_STARTED_AT
    logging.info("startup complete elapsed_seconds=%.3f", startup_elapsed_seconds)
    if args.open_browser:
        browser_timer = threading.Timer(1.0, lambda: webbrowser.open(url))
        browser_timer.daemon = True
        browser_timer.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
