"""Serve the local MI2LaTeX image-to-LaTeX interface."""
import argparse
from base64 import b64encode
from dataclasses import dataclass
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import re
from struct import pack
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from threading import Lock
import traceback
import webbrowser

import numpy as np
from PIL import Image, ImageOps
import torch

from data import grayscale_on_white, preprocess_image
from metrics import FormulaRenderer
from runner import choose_device, predict_split, restore
from screenshot_inference import inspect_screenshot, repetitive_output, rescale_ink
from screenshot_inference import split_at_wide_gap, split_fraction, visual_mask, visual_match
from vision_api import VisionClient, VisionError


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DEFAULT_CHECKPOINT = ROOT / "outputs/paper_bidir_scheduled/mle_best.pt"
MAX_UPLOAD_BYTES = 10 * 1024**2
MAX_SOURCE_PIXELS = 24_000_000
MAX_MODEL_PIXELS = 600_000
FORMATS = {"PNG", "JPEG", "WEBP"}
SCREENSHOT_DECODE_STEPS = 192
GOOD_VISUAL_MATCH = 0.76
MIN_VISUAL_IMPROVEMENT = 0.06
LARGE_OPERATOR = re.compile(r"(\\(?:sum|prod|coprod|bigcup|bigcap|bigvee|bigwedge|bigoplus|bigotimes))(?=\s*[_^])")
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class UploadError(ValueError):
    pass


def load_prepared_image_hashes(data_root):
    hashes = set()
    for split in ("train", "val", "test"):
        for manifest in data_root.glob(f"*/{split}.jsonl"):
            with manifest.open(encoding="utf-8") as source:
                for line in source:
                    if '"prepared_pixels_sha256"' in line:
                        digest = json.loads(line).get("prepared_pixels_sha256")
                        if digest:
                            hashes.add(digest)
    return hashes


def read_upload(payload, prepared_hashes):
    prepared = False
    try:
        with Image.open(BytesIO(payload)) as image:
            if image.format not in FORMATS or getattr(image, "is_animated", False):
                raise UploadError("请选择静态 PNG、JPG 或 WebP 图片。")
            if image.width * image.height > MAX_SOURCE_PIXELS:
                raise UploadError("图片分辨率过大，请先裁剪到公式区域。")
            if image.getexif().get(274, 1) in range(2, 9):
                return ImageOps.exif_transpose(image).convert("RGBA"), prepared
            elif (prepared_hashes and image.format == "PNG" and image.mode in {"L", "RGB"}
                  and image.width * image.height <= MAX_MODEL_PIXELS):
                # Match prepare_data.py's dimensions and grayscale pixel fingerprint.
                digest = sha256(pack(">II", *image.size))
                digest.update(image.convert("L").tobytes())
                prepared = digest.hexdigest() in prepared_hashes
            return image.copy(), prepared
    except Image.DecompressionBombError as exc:
        raise UploadError("图片分辨率过大，请先裁剪到公式区域。") from exc
    except (OSError, SyntaxError) as exc:
        raise UploadError("无法读取这张图片，请选择未损坏的 PNG、JPG 或 WebP 文件。") from exc
    except UploadError:
        raise


def model_tensor(image, *, prepared=False):
    try:
        canvas = image.convert("L") if prepared else preprocess_image(image)[0]
    except ValueError as exc:
        raise UploadError("图片中没有可识别的笔迹，请检查公式是否清晰。") from exc
    if canvas.width * canvas.height > MAX_MODEL_PIXELS:
        raise UploadError("公式区域过大，请裁剪到一条公式后再试。")
    pixels = np.asarray(canvas, dtype=np.float32)
    return torch.from_numpy((255.0 - pixels) / 255.0).unsqueeze(0)


@dataclass
class Candidate:
    latex: str
    termination: str
    repeated: bool
    preview: Image.Image | None = None
    preview_error: str | None = None
    visual_score: float = 0.0

    def render(self, renderer, reference):
        if not self.latex or self.repeated:
            return
        try:
            # This renderer profile includes amssymb and amsfonts.
            rendered = renderer.render(self.latex, imege=True) if renderer else None
            if rendered is not None:
                if rendered.path is not None:
                    with Image.open(rendered.path) as image:
                        self.preview = image.copy()
                    if reference is not None:
                        self.visual_score = visual_match(reference, self.preview)
                    return
                if rendered.status in {"invalid_formula", "blank"}:
                    self.preview_error = "这条 LaTeX 未能渲染成图片，请核对公式。"
                    return
        except (OSError, RuntimeError, ImportError, ValueError, SubprocessError):
            traceback.print_exc()
        self.preview_error = "本机公式渲染暂不可用，仍可复制 LaTeX 源码。"

    def response(self, *, review=False):
        png = None
        if self.preview is not None:
            self.preview.thumbnail((1600, 640), Image.Resampling.LANCZOS)
            with BytesIO() as buffer:
                self.preview.save(buffer, format="PNG")
                png = b64encode(buffer.getvalue()).decode("ascii")
        return {
            "latex": self.latex,
            "termination": self.termination,
            "formula_png": png,
            "formula_error": self.preview_error,
            "needs_review": review,
        }

    def matches_image(self):
        return self.termination == "eos" and self.visual_score >= GOOD_VISUAL_MATCH

    def preferred_to(self, other):
        if not self.latex or self.repeated:
            return False
        if not other.latex or other.repeated:
            return True
        if self.preview is not None and other.preview is None:
            return True
        if (self.preview is None) != (other.preview is None):
            return False
        if self.termination == "eos" and other.termination != "eos":
            return True
        return self.termination == other.termination and self.visual_score >= other.visual_score + MIN_VISUAL_IMPROVEMENT


def open_renderer(directory):
    try:
        return FormulaRenderer(directory)
    except (OSError, RuntimeError, ImportError, ValueError, SubprocessError):
        return None


def recognize_with_vision(payload, vision):
    image, _ = read_upload(payload, set())
    image.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
    with BytesIO() as buffer:
        grayscale_on_white(image).save(buffer, format="PNG")
        latex = vision.transcribe(buffer.getvalue())
    candidate = Candidate(latex, "eos", False)
    with TemporaryDirectory(prefix="mi2latex-vision-") as directory:
        renderer = open_renderer(directory)
        candidate.render(renderer, None)
        if renderer is not None and candidate.preview is None:
            raise VisionError("这次大模型返回的 LaTeX 未能渲染为公式图片，请重试。")
        return candidate.response()


class Recognizer:
    def __init__(self, checkpoint, device):
        self.device = choose_device(device)
        self.model, state = restore(checkpoint, self.device)
        self.vocab = state["vocab"]
        self.config = state["config"]
        self.max_steps = state["decode_max_steps"]
        self.epoch = state["epoch"]
        self.prepared_image_hashes = load_prepared_image_hashes(ROOT / "data")
        self.lock = Lock()

    def decode(self, tensor, steps, *, completed=False):
        config = {**self.config, "prefer_completed": True} if completed else self.config
        row, = predict_split(self.model, [(tensor.unsqueeze(0), None, [{}])], self.device,
                             self.vocab, config, steps)
        tokens = row["prediction_tokens"]
        return Candidate(row["prediction"], row["termination"], repetitive_output(tokens, row["termination"]))

    def recognize(self, payload):
        image, prepared = read_upload(payload, self.prepared_image_hashes)
        with TemporaryDirectory(prefix="mi2latex-preview-") as directory:
            renderer = open_renderer(directory)
            if prepared:
                # Preserve the evaluation input and decode path for prepared samples.
                candidate = self.decode(model_tensor(image, prepared=True), self.max_steps)
                candidate.repeated = False
                candidate.render(renderer, None)
                return candidate.response()
            return self.recognize_upload(image, renderer)

    def recognize_upload(self, image, renderer):
        try:
            screenshot = inspect_screenshot(image)
        except ValueError as exc:
            raise UploadError("图片中没有可识别的笔迹，请检查公式是否清晰。") from exc
        reference = visual_mask(screenshot.ink) if renderer else None
        retry_steps = min(self.max_steps, SCREENSHOT_DECODE_STEPS)
        first_steps = retry_steps if screenshot.needs_adaptation else self.max_steps
        original = model_tensor(image)
        first = self.decode(original, first_steps)
        first.render(renderer, reference)
        if first.matches_image() or (not screenshot.needs_adaptation and first.termination == "eos"
                                    and first.latex and not first.repeated and renderer is None):
            return first.response()

        best = first
        rendered = {first.latex: first}
        for variant in screenshot.rescaled_inputs():
            tensor = model_tensor(variant)
            if torch.equal(original, tensor):
                continue
            candidate = self.decode(tensor, retry_steps, completed=True)
            cached = rendered.get(candidate.latex)
            if cached is None:
                candidate.render(renderer, reference)
                rendered[candidate.latex] = candidate
            else:
                candidate.preview = cached.preview
                candidate.preview_error = cached.preview_error
                candidate.visual_score = cached.visual_score
            if candidate.preferred_to(best):
                best = candidate
            if best.visual_score >= 0.93 and best.termination == "eos":
                break

        if screenshot.needs_adaptation and renderer and not best.matches_image():
            fraction = self.recover_fraction(screenshot.ink, renderer, reference)
            if fraction and fraction.preferred_to(best):
                return fraction.response(review=True)

        if (first_steps < self.max_steps and first.termination == "length_cap" and not first.repeated
                and (best.termination != "eos" or best.preview is None)):
            complete = self.decode(original, self.max_steps, completed=True)
            complete.render(renderer, reference)
            if complete.preferred_to(best):
                best = complete
        if not best.latex or best.repeated:
            raise UploadError("已尝试裁边、调整对比度和缩放，仍未能还原公式。请截取单条公式后再试。")
        return best.response(review=not best.matches_image())

    def recognize_part(self, ink, renderer):
        mask = visual_mask(ink)
        heights = (48, 62, 74) if ink.width < 1.35 * ink.height else (54, 68, 74)
        best = None
        for image in rescale_ink(ink, heights):
            candidate = self.decode(model_tensor(image), min(self.max_steps, 96), completed=True)
            candidate.render(renderer, mask)
            if candidate.termination == "eos" and (best is None or candidate.visual_score > best.visual_score):
                best = candidate
            if best and best.visual_score >= 0.89:
                break
        return best if best and best.visual_score >= 0.68 else None

    def recover_fraction(self, ink, renderer, reference):
        parts = split_fraction(ink)
        if parts is None:
            return None
        prefix, numerator, denominator, suffix = parts
        left = self.recognize_part(prefix, renderer) if prefix else None
        bottom = self.recognize_part(denominator, renderer)
        if (prefix and left is None) or bottom is None:
            return None

        ending = ""
        if suffix:
            if suffix.height <= 0.24 * ink.height and suffix.width <= 0.11 * ink.height:
                mask = visual_mask(suffix)
                punctuation = [Candidate(symbol, "eos", False) for symbol in (",", ".", ";", ":")]
                for candidate in punctuation:
                    candidate.render(renderer, mask)
                last = max(punctuation, key=lambda candidate: candidate.visual_score)
            else:
                last = self.recognize_part(suffix, renderer)
            if last is None or last.visual_score < 0.68:
                return None
            ending = last.latex

        top = self.recognize_part(numerator, renderer)
        terms = split_at_wide_gap(numerator)
        if terms:
            first, second = (self.recognize_part(term, renderer) for term in terms)
            if first and second:
                joined = Candidate(r"\, ".join((first.latex, second.latex)), "eos", False)
                joined.render(renderer, visual_mask(numerator))
                if joined.visual_score >= 0.68 and (top is None or joined.visual_score > top.visual_score + 0.03):
                    top = joined
        if top is None:
            return None

        best = None
        lhs = left.latex if left else ""
        display_parts = [r"\displaystyle " + part.latex for part in (top, bottom)]
        limits_parts = [LARGE_OPERATOR.sub(lambda match: match[0] + r"\limits", part.latex)
                        for part in (top, bottom)]
        for upper, lower in (limits_parts, display_parts):
            latex = rf"{lhs} \frac{{{upper}}}{{{lower}}}{ending}".strip()
            candidate = Candidate(latex, "eos", False)
            candidate.render(renderer, reference)
            if candidate.preview is not None and (best is None or candidate.visual_score > best.visual_score):
                best = candidate
        return best


class AppServer(ThreadingHTTPServer):
    def __init__(self, address, recognizer, vision=None, vision_error=None):
        self.recognizer = recognizer
        self.vision = vision
        self.vision_error = vision_error
        self.vision_lock = Lock()
        super().__init__(address, AppHandler)


class AppHandler(BaseHTTPRequestHandler):
    def send_body(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; base-uri 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, status, payload):
        self.send_body(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/api/status":
            model = self.server.recognizer
            self.send_json(HTTPStatus.OK, {
                "device": str(model.device),
                "epoch": model.epoch,
                "vision_available": self.server.vision is not None,
                "vision_model": self.server.vision.model if self.server.vision else None,
                "vision_error": self.server.vision_error,
            })
            return
        asset = STATIC_FILES.get(self.path)
        if asset is None:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "页面不存在。"})
            return
        filename, content_type = asset
        self.send_body(HTTPStatus.OK, (WEB / filename).read_bytes(), content_type)

    def do_POST(self):
        if self.path not in {"/api/recognize", "/api/retry"}:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在。"})
            return
        port = self.server.server_port
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "请从本地识别页面上传图片。"})
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = 0
        if size <= 0:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "请选择一张图片。"})
            return
        if size > MAX_UPLOAD_BYTES:
            self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "图片文件请控制在 10 MB 以内。"})
            return
        retry = self.path == "/api/retry"
        recognizer = self.server.recognizer
        vision = self.server.vision
        if retry and vision is None:
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {
                "error": self.server.vision_error or "请配置大模型 API 后重启本地服务。",
            })
            return
        lock = self.server.vision_lock if retry else recognizer.lock
        if not lock.acquire(blocking=False):
            self.send_json(HTTPStatus.CONFLICT, {"error": "当前模型正在处理另一张图片，请稍后再试。"})
            return
        try:
            self.connection.settimeout(15)
            payload = self.rfile.read(size)
            if len(payload) != size:
                raise UploadError("图片上传不完整，请重新选择文件。")
            result = recognize_with_vision(payload, vision) if retry else recognizer.recognize(payload)
        except UploadError as exc:
            self.send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
        except VisionError as exc:
            self.send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
        except TimeoutError:
            self.send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": "上传超时，请重试。"})
        except Exception:
            traceback.print_exc()
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "转换失败，请尝试裁剪图片后重试。"})
        else:
            self.send_json(HTTPStatus.OK, result)
        finally:
            lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cpu", help="cpu, auto, mps or cuda:0")
    parser.add_argument("--open", action="store_true", help="open the local page in a browser")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port 必须在 0 到 65535 之间。")
    if not args.checkpoint.is_file():
        parser.error(f"未找到模型检查点 {args.checkpoint}。")
    torch.set_num_threads(4)
    recognizer = Recognizer(args.checkpoint, args.device)
    vision, vision_error = None, None
    try:
        vision = VisionClient.from_environment()
    except VisionError as exc:
        vision_error = str(exc)
        print(f"大模型重试配置有误。{vision_error}", flush=True)
    with AppServer(("127.0.0.1", args.port), recognizer, vision, vision_error) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"MI2LaTeX 已就绪（第 {recognizer.epoch} 轮，{recognizer.device}）\n{url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nMI2LaTeX 已停止。", flush=True)


if __name__ == "__main__":
    main()
