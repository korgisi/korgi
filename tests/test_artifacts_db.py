"""Postgres repository and `/api/v1/artifacts` HTTP tests against Alembic-migrated DB.

Skipped when Postgres (`PGHOST`) is unavailable.
"""

from __future__ import annotations

import unittest
from datetime import UTC, datetime, timedelta

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from shared_db_case import SharedDbTestCase
from sqlalchemy import select
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.api.dependencies import CurrentUser, require_user
from src.core.settings import Settings
from src.db.models import Artifact, ArtifactVersion, Bot, Chat
from src.domain.artifact import (
    ArtifactEdit,
    ArtifactPatchError,
    ArtifactRepository,
    ArtifactValidationError,
)
from src.domain.chat.repository import ChatRepository
from src.jobs.incognito_purge import incognito_purge
from src.tools.idempotency import tool_idempotency_key


class TestArtifactsRepositoryAndApiDb(SharedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        async with self.Session() as session, session.begin():
            session.add_all(
                [
                    Bot(id="bot-1", user_id="u1", name="Builder"),
                    Bot(id="bot-2", user_id="u1", name="Reviewer"),
                    Chat(id="c2", user_id="u1", title="Second Chat"),
                    Chat(
                        id="c-incog",
                        user_id="u1",
                        title="Incognito",
                        is_incognito=True,
                        updated_at=datetime.now(UTC).replace(tzinfo=None)
                        - timedelta(hours=72),
                    ),
                    Chat(id="c-other", user_id="user-2", title="Other User Chat"),
                ]
            )

    def _app(self):
        settings = Settings(
            database_url=self.url,
            **ADMIN_SETTINGS,
            **OPENROUTER_SETTINGS,
            **S3_SETTINGS,
            **SECRET_SETTINGS,
        )
        app = create_app(settings, engine=self.engine)
        app.dependency_overrides[require_user] = lambda: CurrentUser(id="u1")
        return app

    async def test_create_patch_idempotency_and_cross_bot_attribution(self) -> None:
        create_key = tool_idempotency_key("artifact_create", "run-1", "call-1")
        v1 = await ArtifactRepository.create(
            user_id="u1",
            chat_id="c1",
            title="Counter Page",
            kind="html",
            content="<h1>0</h1><button>+1</button>",
            summary="Initial v1",
            bot_id="bot-1",
            idempotency_key=create_key,
        )
        self.assertEqual(v1.version, 1)
        self.assertEqual(v1.bot_id, "bot-1")
        self.assertEqual(v1.bot_name, "Builder")

        # Retrying with the same idempotency key returns v1 without duplicating.
        v1_retry = await ArtifactRepository.create(
            user_id="u1",
            chat_id="c1",
            title="Counter Page",
            kind="html",
            content="<h1>0</h1><button>+1</button>",
            summary="Initial v1",
            bot_id="bot-1",
            idempotency_key=create_key,
        )
        self.assertEqual(v1_retry.artifact_id, v1.artifact_id)
        self.assertEqual(v1_retry.version, 1)

        # Failed patch does not write a version.
        with self.assertRaises(ArtifactPatchError) as ctx:
            await ArtifactRepository.update(
                artifact_id=v1.artifact_id,
                user_id="u1",
                edits=[ArtifactEdit("missing", "x")],
                bot_id="bot-2",
            )
        self.assertEqual(ctx.exception.error, "patch_anchor_not_found")

        # Cross-bot surgical patch creates v2 attributed to Reviewer.
        update_key = tool_idempotency_key("artifact_update", "run-2", "call-2")
        v2 = await ArtifactRepository.update(
            artifact_id=v1.artifact_id,
            user_id="u1",
            summary="Add reset button",
            edits=[
                ArtifactEdit(
                    "<button>+1</button>",
                    "<button>+1</button><button>Reset</button>",
                )
            ],
            bot_id="bot-2",
            idempotency_key=update_key,
        )
        self.assertEqual(v2.version, 2)
        self.assertEqual(v2.bot_id, "bot-2")
        self.assertEqual(v2.bot_name, "Reviewer")

        # Retrying update with the same idempotency key does not create v3.
        v2_retry = await ArtifactRepository.update(
            artifact_id=v1.artifact_id,
            user_id="u1",
            summary="Add reset button",
            edits=[
                ArtifactEdit(
                    "<button>+1</button>",
                    "<button>+1</button><button>Reset</button>",
                )
            ],
            bot_id="bot-2",
            idempotency_key=update_key,
        )
        self.assertEqual(v2_retry.version, 2)

        detail = await ArtifactRepository.get_detail(v1.artifact_id, "u1")
        self.assertIsNotNone(detail)
        assert detail is not None
        self.assertEqual(detail.latest_version, 2)
        self.assertIn("<button>Reset</button>", detail.content)
        self.assertEqual(
            [(v.version, v.bot_id, v.bot_name) for v in detail.versions],
            [(1, "bot-1", "Builder"), (2, "bot-2", "Reviewer")],
        )

    async def test_chat_delete_and_incognito_purge_cascade_cleanly(self) -> None:
        # Creating an incognito artifact on a regular chat (or vice versa) is rejected.
        with self.assertRaises(ArtifactValidationError) as mismatch_reg:
            await ArtifactRepository.create(
                user_id="u1",
                chat_id="c2",
                title="Leaked Incognito",
                kind="markdown",
                content="# Should not persist",
                incognito=True,
            )
        self.assertEqual(mismatch_reg.exception.error, "incognito_mode_mismatch")

        with self.assertRaises(ArtifactValidationError) as mismatch_incog:
            await ArtifactRepository.create(
                user_id="u1",
                chat_id="c-incog",
                title="Mismatched Regular",
                kind="markdown",
                content="# Should not persist",
                incognito=False,
            )
        self.assertEqual(mismatch_incog.exception.error, "incognito_mode_mismatch")

        reg = await ArtifactRepository.create(
            user_id="u1",
            chat_id="c2",
            title="Doc",
            kind="markdown",
            content="# Hello",
            incognito=False,
        )
        incog = await ArtifactRepository.create(
            user_id="u1",
            chat_id="c-incog",
            title="Secret Notes",
            kind="markdown",
            content="# Secret",
            incognito=True,
        )

        # Incognito artifacts never appear in list_for_user.
        listed = await ArtifactRepository.list_for_user("u1")
        self.assertEqual([a.id for a in listed], [reg.artifact_id])

        # Cross-mode reads/updates are blocked; same-mode incognito works.
        self.assertIsNone(
            await ArtifactRepository.get_with_version(
                reg.artifact_id, "u1", incognito=True
            )
        )
        self.assertIsNone(
            await ArtifactRepository.get_with_version(
                incog.artifact_id, "u1", incognito=False
            )
        )
        with self.assertRaises(LookupError):
            await ArtifactRepository.update(
                artifact_id=reg.artifact_id,
                user_id="u1",
                content="# Leaked",
                incognito=True,
            )
        with self.assertRaises(LookupError):
            await ArtifactRepository.update(
                artifact_id=incog.artifact_id,
                user_id="u1",
                content="# Hijacked",
                incognito=False,
            )
        incog_v2 = await ArtifactRepository.update(
            artifact_id=incog.artifact_id,
            user_id="u1",
            content="# Secret v2",
            incognito=True,
        )
        self.assertEqual(incog_v2.version, 2)

        # Deleting a chat cascades its artifacts and versions.
        deleted = await ChatRepository.delete_owned("c2", "u1")
        self.assertTrue(deleted)
        self.assertIsNone(await ArtifactRepository.get_detail(reg.artifact_id, "u1"))

        # Running incognito-purge cascades incognito chat artifacts.
        await incognito_purge()
        async with self.Session() as session:
            remaining_arts = list(
                await session.scalars(
                    select(Artifact.id).where(
                        Artifact.id.in_([reg.artifact_id, incog.artifact_id])
                    )
                )
            )
            remaining_vers = list(
                await session.scalars(
                    select(ArtifactVersion.id).where(
                        ArtifactVersion.artifact_id.in_(
                            [reg.artifact_id, incog.artifact_id]
                        )
                    )
                )
            )
        self.assertEqual(remaining_arts, [])
        self.assertEqual(remaining_vers, [])

    async def test_http_endpoints_filters_chat_detail_and_ownership(self) -> None:
        a1 = await ArtifactRepository.create(
            user_id="u1",
            chat_id="c1",
            title="App",
            kind="html",
            content="<h1>v1</h1>",
            summary="First",
            bot_id="bot-1",
        )
        await ArtifactRepository.update(
            artifact_id=a1.artifact_id,
            user_id="u1",
            summary="Second",
            edits=[ArtifactEdit("<h1>v1</h1>", "<h1>v2</h1>")],
            bot_id="bot-2",
        )
        a2 = await ArtifactRepository.create(
            user_id="u1",
            chat_id="c2",
            title="Flow",
            kind="mermaid",
            content="flowchart LR\n  A --> B",
        )
        incog = await ArtifactRepository.create(
            user_id="u1",
            chat_id="c-incog",
            title="Incognito Page",
            kind="html",
            content="<p>ephemeral</p>",
        )
        other = await ArtifactRepository.create(
            user_id="user-2",
            chat_id="c-other",
            title="Other",
            kind="code",
            language="python",
            content="x = 1",
        )

        app = self._app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # List excludes incognito and other user's artifacts.
            res = await client.get("/api/v1/artifacts")
            self.assertEqual(res.status_code, 200)
            ids = [item["id"] for item in res.json()]
            self.assertCountEqual(ids, [a1.artifact_id, a2.artifact_id])
            self.assertNotIn(incog.artifact_id, ids)
            self.assertNotIn(other.artifact_id, ids)

            # Filters: botId, chatId, kind
            res_bot = await client.get("/api/v1/artifacts", params={"botId": "bot-1"})
            self.assertEqual([i["id"] for i in res_bot.json()], [a1.artifact_id])

            res_chat = await client.get("/api/v1/artifacts", params={"chatId": "c2"})
            self.assertEqual([i["id"] for i in res_chat.json()], [a2.artifact_id])

            res_kind = await client.get("/api/v1/artifacts", params={"kind": "mermaid"})
            self.assertEqual([i["id"] for i in res_kind.json()], [a2.artifact_id])

            # Detail returns latest content + ordered version summaries.
            detail_res = await client.get(f"/api/v1/artifacts/{a1.artifact_id}")
            self.assertEqual(detail_res.status_code, 200)
            detail = detail_res.json()
            self.assertEqual(detail["content"], "<h1>v2</h1>")
            self.assertEqual(detail["latestVersion"], 2)
            self.assertEqual(
                [(v["version"], v["botName"]) for v in detail["versions"]],
                [(1, "Builder"), (2, "Reviewer")],
            )

            # Specific version detail returns v1 content.
            v1_res = await client.get(f"/api/v1/artifacts/{a1.artifact_id}/versions/1")
            self.assertEqual(v1_res.status_code, 200)
            self.assertEqual(v1_res.json()["content"], "<h1>v1</h1>")
            self.assertEqual(v1_res.json()["botName"], "Builder")

            # Missing version -> 404.
            missing_v = await client.get(
                f"/api/v1/artifacts/{a1.artifact_id}/versions/99"
            )
            self.assertEqual(missing_v.status_code, 404)

            # Other user's artifact -> 404.
            other_res = await client.get(f"/api/v1/artifacts/{other.artifact_id}")
            self.assertEqual(other_res.status_code, 404)

            # GET /api/v1/chats/{id} includes chat's artifacts summary list.
            chat_res = await client.get("/api/v1/chats/c1")
            self.assertEqual(chat_res.status_code, 200)
            chat_artifacts = chat_res.json()["artifacts"]
            self.assertEqual([a["id"] for a in chat_artifacts], [a1.artifact_id])
            self.assertEqual(chat_artifacts[0]["latestVersion"], 2)

            # DELETE /api/v1/artifacts/{id} removes artifact (and is idempotent).
            del_res = await client.delete(f"/api/v1/artifacts/{a2.artifact_id}")
            self.assertEqual(del_res.status_code, 200)
            self.assertEqual(del_res.json(), {"ok": True})
            after_del = await client.get(f"/api/v1/artifacts/{a2.artifact_id}")
            self.assertEqual(after_del.status_code, 404)


if __name__ == "__main__":
    unittest.main()
