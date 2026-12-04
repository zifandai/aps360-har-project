"""Serve the local C192 prediction UI and its same-origin CSV API."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import math
from pathlib import Path
import sys
from threading import Thread
from typing import cast
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser

import numpy as np

from ..data import CHANNELS, WINDOW_LENGTH
from .inference import (
    CHECKPOINT, CHECKPOINT_SHA256, MODEL_VERSION, PREPROCESSING, PREDICTION_MODES, CpuPredictor,
    Standardization,
)
from .signal_quality import assess_signal


STATIC_DIR = Path(__file__).resolve().parents[1] / "web"
MAX_CSV_BYTES = 256 * 1024
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".ico": "image/x-icon",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".woff2": "font/woff2",
}


class RequestError(ValueError):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def read_browser_csv(raw: bytes) -> np.ndarray:
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise RequestError("Save the file as a UTF-8 CSV, then select it again.") from None

    if "\r\r\n" in content:
        # Some iPhone exports add an extra CR to every CRLF. Repair the uniform
        # pattern while keeping empty records and other line-ending styles intact.
        lines = content.split("\r\r\n")
        if all("\r" not in line and "\n" not in line for line in lines):
            content = "\r\n".join(lines)

    reader = csv.reader(StringIO(content, newline=""), strict=True)
    samples = []
    try:
        header = tuple(next(reader, ()))
        if header != CHANNELS:
            raise RequestError(f"Line 1 has the wrong column names or order. Use {', '.join(CHANNELS)}.")
        for row in reader:
            line = reader.line_num
            if len(samples) == WINDOW_LENGTH:
                raise RequestError(f"Expected {WINDOW_LENGTH} sample rows. Extra data starts on line {line}.")
            if len(row) != len(CHANNELS):
                raise RequestError(f"Line {line} has {len(row)} columns. Expected {len(CHANNELS)}.")
            values = []
            for name, item in zip(CHANNELS, row):
                try:
                    value = float(item)
                except ValueError:
                    raise RequestError(f"Enter a number for {name} on line {line}.") from None
                if not math.isfinite(value):
                    raise RequestError(f"Enter a finite number for {name} on line {line}.")
                values.append(value)
            samples.append(values)
    except csv.Error:
        raise RequestError(f"Invalid CSV on line {max(reader.line_num, 1)}. Check the quotes and commas.") from None

    if len(samples) != WINDOW_LENGTH:
        raise RequestError(f"Found {len(samples)} sample rows after the header. Expected {WINDOW_LENGTH}.")
    return np.asarray(samples, dtype=np.float64)


class PredictionServer(ThreadingHTTPServer):
    def __init__(self, port: int, static_dir: Path, checkpoint: Path, preprocessing: Path):
        self.static_dir = static_dir.resolve()
        self.predictor = None
        self.standardization = None
        self.model_error = self.load_assets(checkpoint, preprocessing)
        super().__init__(("127.0.0.1", port), PredictionHandler)

    @property
    def authority(self) -> str:
        return f"127.0.0.1:{self.server_port}"

    @property
    def url(self) -> str:
        return f"http://{self.authority}/"

    def load_assets(self, checkpoint: Path, preprocessing: Path) -> str | None:
        if not checkpoint.is_file() or not preprocessing.is_file():
            missing = checkpoint.name if not checkpoint.is_file() else preprocessing.name
            return f"Missing {missing}. Extract the app again or check the model path used to start it."
        try:
            standardization = Standardization.load(preprocessing)
            predictor = CpuPredictor.load(checkpoint, expected_sha256=CHECKPOINT_SHA256)
        except Exception as error:
            print(f"Model startup failed: {error}", file=sys.stderr, flush=True)
            return "Could not load the model or preprocessing file. Download and extract the full app again."
        if predictor.preprocessing_sha256 != standardization.sha256:
            return "The model and preprocessing files do not match. Use both files from the same app package."

        self.predictor = predictor
        self.standardization = standardization
        return None


class PredictionHandler(BaseHTTPRequestHandler):
    timeout = 10

    @property
    def prediction_server(self) -> PredictionServer:
        return cast(PredictionServer, self.server)

    def log_message(self, format, *args):
        # Keep filenames and other request data out of the launcher's output.
        pass

    def send_payload(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            # The browser may replace the input or close the tab during a request.
            pass

    def send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_payload(status, body, "application/json; charset=utf-8")

    def check_origin(self) -> bool:
        server = self.prediction_server
        expected = server.url.rstrip("/")
        if self.headers.get("Host") == server.authority and self.headers.get("Origin", expected) == expected:
            return True
        self.send_json(HTTPStatus.FORBIDDEN, {"error": "Use the app launcher to open the local prediction page."})
        return False

    def serve_static(self, route: str) -> None:
        relative = "index.html" if route == "/" else unquote(route).lstrip("/")
        static_dir = self.prediction_server.static_dir
        try:
            path = (static_dir / relative).resolve()
        except (OSError, ValueError):
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Page or file not found."})
            return
        content_type = STATIC_TYPES.get(path.suffix.lower())
        if not path.is_relative_to(static_dir) or content_type is None or not path.is_file():
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Page or file not found."})
            return
        try:
            body = path.read_bytes()
        except OSError:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Could not read an app file. Extract the app again."})
            return
        self.send_payload(HTTPStatus.OK, body, content_type)

    def do_GET(self) -> None:
        if not self.check_origin():
            return
        route = urlsplit(self.path).path
        if route == "/api/status":
            model_error = self.prediction_server.model_error
            status = {"ready": model_error is None, "model_version": MODEL_VERSION}
            if model_error:
                status["error"] = model_error
            self.send_json(HTTPStatus.OK, status)
            return
        self.serve_static(route)

    def read_upload(self) -> np.ndarray:
        if self.headers.get_content_type() != "text/csv":
            raise RequestError("Choose a CSV file.", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise RequestError("The upload is incomplete. Select the CSV file again.") from None
        if length <= 0:
            raise RequestError("The CSV file is empty.")
        # Consume at most the limit plus one byte. Windows may reset the connection
        # before a client receives the error if a slightly oversized body is unread.
        raw = self.rfile.read(min(length, MAX_CSV_BYTES + 1))
        if length > MAX_CSV_BYTES:
            raise RequestError(
                "The CSV exceeds 256 KiB. Upload a single window of 128 sample rows.",
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        if len(raw) != length:
            raise RequestError("The upload is incomplete. Select the CSV file again.")
        return read_browser_csv(raw)

    def do_POST(self) -> None:
        if not self.check_origin():
            return
        url = urlsplit(self.path)
        try:
            if url.path == "/api/validate":
                samples = self.read_upload()
                result = {
                    "headers": CHANNELS,
                    "row_count": len(samples),
                    "preview": samples[:6].tolist(),
                    "signal_quality": assess_signal(samples, PREDICTION_MODES),
                }
            elif url.path == "/api/predict":
                result = self.predict(parse_qs(url.query, keep_blank_values=True).get("condition", []))
            else:
                raise RequestError("Prediction endpoint not found.", HTTPStatus.NOT_FOUND)
        except RequestError as error:
            self.send_json(error.status, {"error": str(error)})
            return
        except OSError:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Could not read the CSV. Select the file again."})
            return
        self.send_json(HTTPStatus.OK, result)

    def predict(self, modes: list[str]) -> dict:
        if len(modes) != 1 or modes[0] not in PREDICTION_MODES:
            raise RequestError("Choose a valid sensor mode.")
        server = self.prediction_server
        predictor = server.predictor
        standardization = server.standardization
        if server.model_error or predictor is None or standardization is None:
            raise RequestError(
                server.model_error or "The model is unavailable. Restart the app and try again.",
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        samples = self.read_upload()
        mode = modes[0]
        quality = assess_signal(samples, (mode,))[mode]
        if quality["error"]:
            raise RequestError(quality["error"])
        window = standardization.apply(samples)
        try:
            predictions = predictor.predict(window, mode)
        except ValueError:
            raise RequestError("The model could not process this data. Check the units and look for unusual values.") from None
        except RuntimeError:
            raise RequestError("Prediction failed. Restart the app and try again.", HTTPStatus.INTERNAL_SERVER_ERROR) from None
        return {
            "model_version": MODEL_VERSION,
            "predictions": [asdict(item) for item in predictions],
            "signal_quality": quality,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local C192 prediction app.")
    parser.add_argument("--port", type=int, default=0, help="Port number. Use 0 to select a port automatically.")
    parser.add_argument("--static-dir", type=Path, default=STATIC_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--preprocessing", type=Path, default=PREPROCESSING)
    parser.add_argument("--open-browser", action="store_true", help="Open the default browser after starting the app.")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("The port must be between 0 and 65535.")
    if not (args.static_dir / "index.html").is_file():
        parser.error(f"Prediction page not found. Check the directory {args.static_dir}.")
    try:
        server = PredictionServer(args.port, args.static_dir, args.checkpoint, args.preprocessing)
    except OSError as error:
        parser.error(f"Could not start the local prediction service. {error}")
    with server:
        print(server.url, flush=True)
        if args.open_browser:
            Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
