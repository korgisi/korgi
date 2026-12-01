"""`S3Storage`: boto3 calls against a mocked client, plus the whole interface
against a real S3-compatible server when `S3_TEST_ENDPOINT` is set (the
`minio` service in `compose.dev.yml`:
`S3_TEST_ENDPOINT=http://localhost:9000 S3_TEST_BUCKET=korgi
S3_TEST_ACCESS_KEY_ID=minioadmin S3_TEST_SECRET_ACCESS_KEY=minioadmin`)."""

from __future__ import annotations

import os
import unittest
import uuid
from unittest.mock import MagicMock, patch

import requests

from src.core.storage.s3 import DELETE_BATCH_SIZE, S3Storage


def make_storage(client: MagicMock, **overrides: object) -> S3Storage:
    with patch("src.core.storage.s3.boto3.client", return_value=client):
        return S3Storage(
            bucket="test-bucket",
            region="us-east-1",
            access_key_id="key",
            secret_access_key="secret",
            **overrides,  # type: ignore[arg-type]
        )


class TestS3StorageWithMockedClient(unittest.IsolatedAsyncioTestCase):
    async def test_put_sets_type_and_disposition(self) -> None:
        client = MagicMock()
        await make_storage(client).put(
            "uploads/a", b"x", content_type="text/plain", content_disposition="inline"
        )
        client.put_object.assert_called_once_with(
            Bucket="test-bucket",
            Key="uploads/a",
            Body=b"x",
            ContentType="text/plain",
            ContentDisposition="inline",
        )

    async def test_put_without_disposition_omits_it(self) -> None:
        client = MagicMock()
        await make_storage(client).put("uploads/a", b"x", content_type="text/plain")
        self.assertNotIn("ContentDisposition", client.put_object.call_args.kwargs)

    async def test_get_returns_the_body(self) -> None:
        body = MagicMock()
        body.read.return_value = b"docx-bytes"
        client = MagicMock()
        client.get_object.return_value = {"Body": body, "ContentLength": 10}
        result = await make_storage(client).get("uploads/a", max_bytes=100)
        self.assertEqual(result, b"docx-bytes")
        client.get_object.assert_called_once_with(Bucket="test-bucket", Key="uploads/a")

    async def test_get_refuses_an_oversized_content_length(self) -> None:
        client = MagicMock()
        client.get_object.return_value = {"Body": MagicMock(), "ContentLength": 11}
        with self.assertRaises(ValueError):
            await make_storage(client).get("uploads/a", max_bytes=10)

    async def test_get_refuses_an_oversized_body_without_content_length(self) -> None:
        body = MagicMock()
        body.read.return_value = b"x" * 11
        client = MagicMock()
        client.get_object.return_value = {"Body": body}
        with self.assertRaises(ValueError):
            await make_storage(client).get("uploads/a", max_bytes=10)
        body.read.assert_called_once_with(11)

    async def test_sign_puts_the_disposition_in_the_signature(self) -> None:
        client = MagicMock()
        client.generate_presigned_url.return_value = "https://signed"
        url = await make_storage(client).sign(
            "uploads/a", content_disposition="attachment", expires_in=60
        )
        self.assertEqual(url, "https://signed")
        client.generate_presigned_url.assert_called_once_with(
            "get_object",
            Params={
                "Bucket": "test-bucket",
                "Key": "uploads/a",
                "ResponseContentDisposition": "attachment",
            },
            ExpiresIn=60,
        )

    async def test_delete_batches_keys(self) -> None:
        client = MagicMock()
        client.delete_objects.return_value = {}
        keys = [f"uploads/{i}" for i in range(DELETE_BATCH_SIZE + 1)]
        await make_storage(client).delete(keys)
        self.assertEqual(
            [len(call.kwargs["Delete"]["Objects"]) for call in client.delete_objects.call_args_list],
            [DELETE_BATCH_SIZE, 1],
        )

    async def test_delete_raises_when_a_key_fails(self) -> None:
        client = MagicMock()
        client.delete_objects.return_value = {"Errors": [{"Key": "uploads/a"}]}
        with self.assertRaises(RuntimeError):
            await make_storage(client).delete(["uploads/a"])

    def test_force_path_style_and_endpoint_reach_the_client(self) -> None:
        with patch("src.core.storage.s3.boto3.client") as factory:
            S3Storage(
                bucket="b",
                region="r",
                access_key_id="k",
                secret_access_key="s",
                endpoint="http://minio:9000",
                force_path_style=True,
            )
        factory.assert_called_once()
        kwargs = factory.call_args.kwargs
        self.assertEqual(kwargs["endpoint_url"], "http://minio:9000")
        self.assertEqual(kwargs["config"].s3["addressing_style"], "path")

    async def test_public_endpoint_uses_dedicated_signing_client(self) -> None:
        internal_client = MagicMock()
        sign_client = MagicMock()
        sign_client.generate_presigned_url.return_value = "https://s3.example.com/signed"
        with patch(
            "src.core.storage.s3.boto3.client",
            side_effect=[internal_client, sign_client],
        ) as factory:
            storage = S3Storage(
                bucket="test-bucket",
                region="us-east-1",
                access_key_id="key",
                secret_access_key="secret",
                endpoint="http://s3:9000",
                public_endpoint="https://s3.example.com",
                force_path_style=True,
            )

        self.assertEqual(factory.call_count, 2)
        self.assertEqual(factory.call_args_list[0].kwargs["endpoint_url"], "http://s3:9000")
        self.assertEqual(
            factory.call_args_list[1].kwargs["endpoint_url"], "https://s3.example.com"
        )

        await storage.put("uploads/a", b"x", content_type="text/plain")
        internal_client.put_object.assert_called_once()
        sign_client.put_object.assert_not_called()

        url = await storage.sign("uploads/a", expires_in=60)
        self.assertEqual(url, "https://s3.example.com/signed")
        sign_client.generate_presigned_url.assert_called_once()
        internal_client.generate_presigned_url.assert_not_called()


@unittest.skipUnless(
    os.environ.get("S3_TEST_ENDPOINT"), "S3_TEST_ENDPOINT is not set"
)
class TestS3StorageAgainstAServer(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.storage = S3Storage(
            bucket=os.environ.get("S3_TEST_BUCKET", "korgi"),
            region=os.environ.get("S3_TEST_REGION", "us-east-1"),
            access_key_id=os.environ["S3_TEST_ACCESS_KEY_ID"],
            secret_access_key=os.environ["S3_TEST_SECRET_ACCESS_KEY"],
            endpoint=os.environ["S3_TEST_ENDPOINT"],
            force_path_style=os.environ.get("S3_TEST_FORCE_PATH_STYLE", "true") == "true",
        )
        self.key = f"uploads/test-{uuid.uuid4()}"

    async def asyncTearDown(self) -> None:
        await self.storage.delete([self.key])

    async def test_round_trip(self) -> None:
        await self.storage.put(self.key, b"hello", content_type="text/plain")
        self.assertEqual(await self.storage.get(self.key, max_bytes=100), b"hello")
        with self.assertRaises(ValueError):
            await self.storage.get(self.key, max_bytes=2)

        response = requests.get(await self.storage.sign(self.key), timeout=10)
        self.assertEqual((response.status_code, response.content), (200, b"hello"))
        self.assertEqual(response.headers["content-type"], "text/plain")

        download = requests.get(
            await self.storage.sign(self.key, content_disposition='attachment; filename="a.txt"'),
            timeout=10,
        )
        self.assertEqual(download.headers["content-disposition"], 'attachment; filename="a.txt"')

        await self.storage.delete([self.key, f"uploads/missing-{uuid.uuid4()}"])
        self.assertEqual(requests.get(await self.storage.sign(self.key), timeout=10).status_code, 404)


if __name__ == "__main__":
    unittest.main()
