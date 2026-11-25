"""Object storage behind one small interface.

Two schemes:
  s3://bucket/prefix  any S3-compatible store (MinIO, Ceph RGW, SeaweedFS, AWS S3...).
                      Point it elsewhere than AWS with S3_ENDPOINT_URL; credentials come
                      from the usual AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY variables.
  file:///abs/path    a local or shared (NFS/CephFS PVC) directory. Used by the CPU
                      prototype and by clusters that mount shared storage instead.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse
from urllib.request import url2pathname


class ObjectStore(Protocol):
    def upload_dir(self, local_dir: Path, uri: str) -> int: ...
    def download_prefix(self, uri: str, local_dir: Path) -> int: ...
    def read_bytes(self, uri: str) -> bytes: ...
    def write_bytes(self, uri: str, data: bytes) -> None: ...
    def exists(self, uri: str) -> bool: ...


def join(uri: str, *parts: str) -> str:
    out = uri.rstrip("/")
    for part in parts:
        out += "/" + part.strip("/")
    return out


def _files(local_dir: Path):
    for path in sorted(local_dir.rglob("*")):
        if path.is_file():
            yield path, path.relative_to(local_dir).as_posix()


class FileStore:
    @staticmethod
    def path(uri: str) -> Path:
        parsed = urlparse(uri)
        if parsed.scheme != "file":
            raise ValueError(f"not a file:// URI: {uri}")
        return Path(url2pathname(parsed.path))

    def upload_dir(self, local_dir: Path, uri: str) -> int:
        target = self.path(uri)
        count = 0
        for src, rel in _files(Path(local_dir)):
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            count += 1
        return count

    def download_prefix(self, uri: str, local_dir: Path) -> int:
        source = self.path(uri)
        if not source.is_dir():
            raise FileNotFoundError(f"no such prefix: {uri}")
        return FileStore().upload_dir(source, Path(local_dir).resolve().as_uri())

    def read_bytes(self, uri: str) -> bytes:
        return self.path(uri).read_bytes()

    def write_bytes(self, uri: str, data: bytes) -> None:
        path = self.path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def exists(self, uri: str) -> bool:
        return self.path(uri).exists()


class S3Store:
    def __init__(self, endpoint_url: str | None = None):
        import boto3
        from botocore.config import Config

        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or os.environ.get("S3_ENDPOINT_URL") or None,
            region_name=os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-east-1")),
            # Path-style addressing works with every S3-compatible server.
            config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5, "mode": "standard"}),
        )

    @staticmethod
    def split(uri: str) -> tuple[str, str]:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError(f"not an s3:// URI: {uri}")
        return parsed.netloc, parsed.path.lstrip("/")

    def ensure_bucket(self, uri: str) -> None:
        bucket, _ = self.split(uri)
        try:
            self.client.head_bucket(Bucket=bucket)
        except self.client.exceptions.ClientError:
            self.client.create_bucket(Bucket=bucket)

    def upload_dir(self, local_dir: Path, uri: str) -> int:
        bucket, prefix = self.split(uri)
        count = 0
        for src, rel in _files(Path(local_dir)):
            key = f"{prefix.rstrip('/')}/{rel}" if prefix else rel
            self.client.upload_file(str(src), bucket, key)
            count += 1
        return count

    def download_prefix(self, uri: str, local_dir: Path) -> int:
        bucket, prefix = self.split(uri)
        prefix = prefix.rstrip("/") + "/" if prefix else ""
        count = 0
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                rel = obj["Key"][len(prefix):]
                if not rel or rel.endswith("/"):
                    continue
                dest = Path(local_dir) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.client.download_file(bucket, obj["Key"], str(dest))
                count += 1
        if count == 0:
            raise FileNotFoundError(f"no objects under {uri}")
        return count

    def read_bytes(self, uri: str) -> bytes:
        bucket, key = self.split(uri)
        return self.client.get_object(Bucket=bucket, Key=key)["Body"].read()

    def write_bytes(self, uri: str, data: bytes) -> None:
        bucket, key = self.split(uri)
        self.client.put_object(Bucket=bucket, Key=key, Body=data)

    def exists(self, uri: str) -> bool:
        bucket, key = self.split(uri)
        try:
            self.client.head_object(Bucket=bucket, Key=key)
            return True
        except self.client.exceptions.ClientError:
            return False


def store_for(uri: str) -> ObjectStore:
    scheme = urlparse(uri).scheme
    if scheme == "file":
        return FileStore()
    if scheme == "s3":
        return S3Store()
    raise ValueError(f"unsupported storage URI scheme {scheme!r}: {uri}")


def read_json(uri: str) -> Any:
    return json.loads(store_for(uri).read_bytes(uri))


def write_json(uri: str, obj: Any) -> None:
    store_for(uri).write_bytes(uri, json.dumps(obj, indent=2, sort_keys=True).encode())
