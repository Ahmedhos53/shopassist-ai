"""Restore the checked-in catalog's optional prebuilt Chroma snapshot on first use."""

from hashlib import sha256
import json
import logging
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


def fingerprint(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def restore_index(db_dir, catalog_path, manifest_path):
    if not manifest_path.is_file() or db_dir.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if fingerprint(catalog_path) != manifest["catalog_sha256"]:
        return

    db_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=db_dir.parent) as staging:
            workspace = Path(staging)
            bundle = workspace / "index.zip"
            with urlopen(manifest["url"], timeout=60) as response, bundle.open("wb") as stream:
                copyfileobj(response, stream)
            if fingerprint(bundle) != manifest["archive_sha256"]:
                raise ValueError("Chroma snapshot checksum does not match.")
            restored = workspace / "index"
            with ZipFile(bundle) as archive:
                members = [PurePosixPath(item.filename) for item in archive.infolist()]
                if (any(member.is_absolute() or ".." in member.parts or "\\" in str(member) or ":" in str(member)
                        for member in members)
                        or PurePosixPath("chroma.sqlite3") not in members
                        or sum(item.file_size for item in archive.infolist()) > 256 * 1024 * 1024):
                    raise ValueError("Unexpected Chroma snapshot contents.")
                archive.extractall(restored)
            restored.replace(db_dir)
    except (OSError, ValueError, BadZipFile):
        logging.exception("Prebuilt Chroma index unavailable. Building from catalog records.")
