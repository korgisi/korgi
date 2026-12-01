"""S3-compatible adapter: AWS S3, Cloudflare R2, Backblaze B2, MinIO, Garage
and GCS through its interoperability API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import anyio
import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from src.core.storage.base import DEFAULT_SIGN_EXPIRY_SECONDS

if TYPE_CHECKING:
    from src.core.settings import Settings

# DeleteObjects takes at most 1000 keys per request.
DELETE_BATCH_SIZE = 1000


class S3Storage:
    def __init__(
        self,
        *,
        bucket: str,
        region: str,
        access_key_id: str,
        secret_access_key: str,
        endpoint: str | None = None,
        public_endpoint: str | None = None,
        force_path_style: bool = False,
        connect_timeout: float | None = None,
        read_timeout: float | None = None,
        max_attempts: int | None = None,
    ) -> None:
        self._bucket = bucket
        config_kwargs: dict[str, Any] = {
            "signature_version": "s3v4",
            "s3": {"addressing_style": "path" if force_path_style else "auto"},
        }
        if connect_timeout is not None:
            config_kwargs["connect_timeout"] = connect_timeout
        if read_timeout is not None:
            config_kwargs["read_timeout"] = read_timeout
        if max_attempts is not None:
            config_kwargs["retries"] = {"max_attempts": max_attempts}
        client_config = Config(**config_kwargs)
        self._client = boto3.client(
            "s3",
            region_name=region,
            endpoint_url=endpoint or None,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            config=client_config,
        )
        # Presigned URLs include the Host header in their SigV4 signature, so
        # when the server talks to S3 over an internal address (e.g. Docker
        # network) while clients fetch from a public URL, sign with a client
        # configured for the public endpoint.
        signing_endpoint = public_endpoint or endpoint or None
        if signing_endpoint != (endpoint or None):
            self._sign_client = boto3.client(
                "s3",
                region_name=region,
                endpoint_url=signing_endpoint,
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                config=client_config,
            )
        else:
            self._sign_client = self._client

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        connect_timeout: float | None = None,
        read_timeout: float | None = None,
        max_attempts: int | None = None,
    ) -> S3Storage:
        return cls(
            bucket=settings.s3_bucket,
            region=settings.s3_region,
            access_key_id=settings.s3_access_key_id,
            secret_access_key=settings.s3_secret_access_key,
            endpoint=settings.s3_endpoint,
            public_endpoint=settings.s3_public_endpoint,
            force_path_style=settings.s3_force_path_style,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            max_attempts=max_attempts,
        )

    async def check_bucket(self) -> None:
        """Verify that the configured S3 bucket is reachable and accessible."""

        def _head() -> None:
            try:
                self._client.head_bucket(Bucket=self._bucket)
            except (BotoCoreError, ClientError) as exc:
                raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc

        await anyio.to_thread.run_sync(_head)

    async def put(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str,
        content_disposition: str | None = None,
    ) -> None:
        extra: dict[str, Any] = {}
        if content_disposition:
            extra["ContentDisposition"] = content_disposition
        await anyio.to_thread.run_sync(
            lambda: self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
                **extra,
            )
        )

    async def get(self, key: str, *, max_bytes: int) -> bytes:
        return await anyio.to_thread.run_sync(self._get, key, max_bytes)

    def _get(self, key: str, max_bytes: int) -> bytes:
        obj = self._client.get_object(Bucket=self._bucket, Key=key)
        too_large = ValueError(f"Object exceeds max allowed size ({max_bytes} bytes)")
        length = obj.get("ContentLength")
        if length is not None and length > max_bytes:
            raise too_large
        body = obj["Body"].read(max_bytes + 1)
        if len(body) > max_bytes:
            raise too_large
        return body

    async def sign(
        self,
        key: str,
        *,
        content_disposition: str | None = None,
        expires_in: int = DEFAULT_SIGN_EXPIRY_SECONDS,
    ) -> str:
        params = {"Bucket": self._bucket, "Key": key}
        if content_disposition:
            # Part of the signature, so it has to be set at signing time.
            params["ResponseContentDisposition"] = content_disposition
        return await anyio.to_thread.run_sync(
            lambda: self._sign_client.generate_presigned_url(
                "get_object", Params=params, ExpiresIn=expires_in
            )
        )

    async def delete(self, keys: Sequence[str]) -> None:
        await anyio.to_thread.run_sync(self._delete, list(keys))

    def _delete(self, keys: list[str]) -> None:
        for start in range(0, len(keys), DELETE_BATCH_SIZE):
            batch = keys[start : start + DELETE_BATCH_SIZE]
            result = self._client.delete_objects(
                Bucket=self._bucket,
                Delete={"Objects": [{"Key": key} for key in batch], "Quiet": True},
            )
            errors = result.get("Errors") or []
            if errors:
                raise RuntimeError(f"Failed to delete {len(errors)} storage object(s)")
