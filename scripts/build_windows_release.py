"""Build the offline Windows x64 release from the trained C192 model."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import zipfile


PROJECT = Path(__file__).resolve().parents[1]
TEMPLATES = PROJECT / "scripts" / "windows_release"
RELEASE_NAME = "C192-Local-Predictor-1.0.1-windows-x64"
CHECKPOINT = PROJECT / "experiments/m3/C192/runs/aug/42/m3-structure-v2/checkpoint.pt"
PREPROCESSING = PROJECT / "data/uci_har/preprocessing.json"
PYTHON_URL = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embeddable-amd64.zip"
PYTHON_SHA256 = "156c7eea90d58cd7e91a23f28a0056616b13e9f4cf4901b7b99b837b7848c6da"
VC_REDIST_URL = (
    "https://download.visualstudio.microsoft.com/download/pr/78d061c5-9ef3-42ab-98ed-3309d1095dc4/"
    "9C02C9ED120F671B900E6B9471D890E3B2414117A7E53F4AE2E855466FA2B7C9/VC_redist.x64.exe"
)
VC_REDIST_SHA256 = "9c02c9ed120f671b900e6b9471d890e3b2414117a7e53f4ae2e855466fa2b7c9"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_checked(url: str, expected_sha256: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / url.rsplit("/", maxsplit=1)[-1]
    if target.is_file() and sha256(target) == expected_sha256:
        return target

    print(f"Downloading {target.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        download = Path(scratch) / target.name
        with urlopen(url, timeout=60) as response, download.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256(download) != expected_sha256:
            raise ValueError(f"Unexpected SHA-256 for {target.name}.")
        download.replace(target)
    return target


def install_runtime(runtime: Path, cache: Path) -> None:
    python_archive = download_checked(PYTHON_URL, PYTHON_SHA256, cache)
    with zipfile.ZipFile(python_archive) as source:
        source.extractall(runtime)

    runtime.joinpath("python312._pth").write_text(
        "python312.zip\n.\nLib/site-packages\n../app\n", encoding="ascii"
    )
    subprocess.run(
        [
            sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
            "install", "--no-index", "--no-deps", "--no-compile", "--require-hashes",
            "--target", str(runtime / "Lib" / "site-packages"),
            "--requirement", str(TEMPLATES / "requirements.lock"),
        ],
        check=True,
    )
    subprocess.run(
        [
            str(runtime / "python.exe"), "-B", "-c",
            "import numpy, torch; "
            "assert torch.version.cuda is None; "
            "print('Portable runtime:', numpy.__version__, torch.__version__)",
        ],
        check=True,
        cwd=runtime.parent,
    )


def copy_application(bundle: Path) -> None:
    app = bundle / "app"
    source_package = PROJECT / "aps360_har"
    web = source_package / "web"
    for filename in ("index.html", "app.js", "styles.css", "example.csv", "template.csv", "example-attribution.txt"):
        if not web.joinpath(filename).is_file():
            raise FileNotFoundError(f"Missing release asset: {web / filename}")

    release_package = app / "aps360_har"
    release_package.mkdir(parents=True)
    for module in ("__init__.py", "data.py", "models.py", "derived_models.py"):
        shutil.copyfile(source_package / module, release_package / module)
    ignore_caches = shutil.ignore_patterns("__pycache__", "*.pyc", "node_modules")
    for directory in ("local_app", "web"):
        shutil.copytree(source_package / directory, release_package / directory, ignore=ignore_caches)

    model = app / "model"
    model.mkdir()
    for asset in (CHECKPOINT, PREPROCESSING):
        shutil.copyfile(asset, model / asset.name)

    launcher = (TEMPLATES / "Start-C192.cmd").read_text(encoding="utf-8")
    (bundle / "Start-C192.cmd").write_text(launcher, encoding="utf-8", newline="\r\n")
    instructions = (TEMPLATES / "README.txt").read_text(encoding="utf-8")
    (bundle / "README.txt").write_text(instructions, encoding="utf-8", newline="\r\n")


def write_zip(bundle: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging_zip = Path(scratch) / output.name
        with zipfile.ZipFile(staging_zip, mode="w") as archive:
            for path in sorted(bundle.rglob("*")):
                if not path.is_file():
                    continue
                name = path.relative_to(bundle.parent).as_posix()
                member = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
                member.compress_type = zipfile.ZIP_DEFLATED
                member.external_attr = 0o644 << 16
                member.file_size = path.stat().st_size
                with path.open("rb") as source, archive.open(member, "w") as dest:
                    shutil.copyfileobj(source, dest)
        staging_zip.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "dist" / f"{RELEASE_NAME}.zip")
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path(tempfile.gettempdir()) / "aps360-c192-release-downloads-v1",
        help="directory for the verified CPython and Microsoft installer archives",
    )
    args = parser.parse_args()
    if sys.platform != "win32" or platform.machine().upper() != "AMD64" or sys.version_info[:2] != (3, 12):
        parser.error("Build with 64-bit Python 3.12 on Windows.")

    output = args.output.resolve()
    cache = args.cache_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="c192-release-") as scratch:
        bundle = Path(scratch) / "C192-Local-Predictor"
        copy_application(bundle)
        redist = download_checked(VC_REDIST_URL, VC_REDIST_SHA256, cache)
        support = bundle / "support"
        support.mkdir()
        shutil.copyfile(redist, support / redist.name)
        install_runtime(bundle / "runtime", cache)
        print("Creating release ZIP", flush=True)
        write_zip(bundle, output)
    print(f"{output}\nSHA-256: {sha256(output)}", flush=True)


if __name__ == "__main__":
    main()
