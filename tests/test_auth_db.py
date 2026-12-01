"""Single account from the env, login, bearer sessions and password changes,
through the real HTTP app against a migrated Postgres."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import httpx
from auth_fakes import ADMIN_SETTINGS
from openrouter_fakes import OPENROUTER_SETTINGS
from secret_fakes import SECRET_SETTINGS
from shared_db_case import MigratedDbTestCase
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import create_async_engine
from storage_fakes import S3_SETTINGS

from src.api.app import create_app
from src.core.admin_user import sync_admin_user
from src.core.auth import SESSION_RENEW_AFTER, SESSION_TTL
from src.core.login_throttle import FREE_ATTEMPTS, LoginThrottle
from src.core.passwords import hash_password, verify_password
from src.core.settings import Settings
from src.core.tokens import hash_token
from src.db.models import AuthSession, User
from src.runs.engine import RunEngine

PASSWORD = ADMIN_SETTINGS["admin_password"]
V1 = "/api/v1"


def make_settings(**values: object) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url="postgres://db/app",
        **S3_SETTINGS,
        **OPENROUTER_SETTINGS,
        **SECRET_SETTINGS,
        **{**ADMIN_SETTINGS, **values},
    )


def naive_now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class AuthCase(MigratedDbTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        patcher = patch("src.db.engine.get_sessionmaker", return_value=self.Session)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.settings = make_settings()
        self.throttle = LoginThrottle()
        self.client = self.build_client(self.settings)
        self.addAsyncCleanup(self.client.aclose)

    def build_client(self, settings: Settings) -> httpx.AsyncClient:
        app = create_app(
            settings,
            engine=create_async_engine("sqlite+aiosqlite://"),
            run_engine=RunEngine(source=lambda **_: iter(())),
            login_throttle=self.throttle,
        )
        self.app = app
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    async def login(
        self, password: str = PASSWORD, username: str = "admin"
    ) -> httpx.Response:
        return await self.client.post(
            f"{V1}/auth/login", json={"username": username, "password": password}
        )

    async def token(self) -> str:
        response = await self.login()
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["token"]

    @staticmethod
    def bearer(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    async def users(self) -> list[User]:
        async with self.Session() as session:
            return list((await session.scalars(select(User))).all())

    async def session_count(self) -> int:
        async with self.Session() as session:
            return await session.scalar(select(func.count()).select_from(AuthSession))


class TestAdminUserSync(AuthCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        await sync_admin_user(self.settings)

    async def test_fresh_deploy_creates_the_account_and_it_can_log_in(self) -> None:
        users = await self.users()
        self.assertEqual([u.username for u in users], ["admin"])
        self.assertTrue(users[0].password_hash.startswith("$argon2"))
        self.assertNotIn(PASSWORD, users[0].password_hash)
        self.assertEqual((await self.login()).status_code, 200)

    async def test_restart_with_the_same_env_keeps_sessions(self) -> None:
        token = await self.token()
        before = (await self.users())[0]
        await sync_admin_user(self.settings)
        after = (await self.users())[0]
        self.assertEqual(before.password_hash, after.password_hash)
        response = await self.client.get(f"{V1}/me", headers=self.bearer(token))
        self.assertEqual(response.status_code, 200)

    async def test_changed_password_replaces_it_and_invalidates_sessions(self) -> None:
        token = await self.token()
        await sync_admin_user(make_settings(admin_password="a brand new password"))
        response = await self.client.get(f"{V1}/me", headers=self.bearer(token))
        self.assertEqual(response.status_code, 401)
        self.assertEqual(await self.session_count(), 0)
        self.assertEqual((await self.login()).status_code, 401)
        self.assertEqual((await self.login("a brand new password")).status_code, 200)
        self.assertEqual(len(await self.users()), 1)

    async def test_password_hash_env(self) -> None:
        token = await self.token()
        env_hash = hash_password("from a hash")
        settings = make_settings(admin_password=None, admin_password_hash=env_hash)
        await sync_admin_user(settings)
        self.assertEqual(
            (await self.client.get(f"{V1}/me", headers=self.bearer(token))).status_code,
            401,
        )
        self.assertEqual((await self.login("from a hash")).status_code, 200)
        token = await self.token_for("from a hash")
        await sync_admin_user(settings)
        self.assertEqual(
            (await self.client.get(f"{V1}/me", headers=self.bearer(token))).status_code,
            200,
        )

    async def token_for(self, password: str) -> str:
        return (await self.login(password)).json()["token"]

    async def test_password_changed_in_the_app_survives_a_restart(self) -> None:
        token = await self.token()
        response = await self.client.put(
            f"{V1}/me/password",
            headers=self.bearer(token),
            json={"currentPassword": PASSWORD, "newPassword": "changed in the app"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        await sync_admin_user(self.settings)
        self.assertEqual((await self.login("changed in the app")).status_code, 200)
        self.assertEqual(
            (await self.client.get(f"{V1}/me", headers=self.bearer(token))).status_code,
            200,
        )

    async def test_renaming_keeps_the_same_user(self) -> None:
        before = (await self.users())[0].id
        await sync_admin_user(make_settings(admin_username="owner"))
        users = await self.users()
        self.assertEqual([(u.id, u.username) for u in users], [(before, "owner")])
        self.assertEqual((await self.login(username="owner")).status_code, 200)


class TestLoginAndSessions(AuthCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        await sync_admin_user(self.settings)

    async def test_login_returns_a_token_and_the_user(self) -> None:
        response = await self.login()
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["user"]["username"], "admin")
        expires = datetime.fromisoformat(body["expiresAt"])
        remaining = expires - datetime.now(UTC)
        self.assertGreater(remaining, SESSION_TTL - timedelta(minutes=1))
        async with self.Session() as session:
            row = await session.scalar(select(AuthSession))
        self.assertEqual(row.token_hash, hash_token(body["token"]))
        self.assertNotEqual(row.token_hash, body["token"])

    async def test_wrong_credentials_are_unauthorized(self) -> None:
        for response in (
            await self.login("wrong password"),
            await self.login(username="nobody"),
        ):
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["error"]["code"], "unauthorized")
        self.assertEqual(await self.session_count(), 0)

    async def test_me_needs_a_session(self) -> None:
        for headers in (
            {},
            {"Authorization": "Bearer nope"},
            {"Authorization": "Basic abc"},
        ):
            response = await self.client.get(f"{V1}/me", headers=headers)
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["error"]["code"], "unauthorized")
        response = await self.client.get(
            f"{V1}/me", headers=self.bearer(await self.token())
        )
        self.assertEqual(response.json()["username"], "admin")

    async def test_logout_ends_only_that_session(self) -> None:
        first, second = await self.token(), await self.token()
        response = await self.client.post(
            f"{V1}/auth/logout", headers=self.bearer(first)
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            (await self.client.get(f"{V1}/me", headers=self.bearer(first))).status_code,
            401,
        )
        self.assertEqual(
            (
                await self.client.get(f"{V1}/me", headers=self.bearer(second))
            ).status_code,
            200,
        )
        self.assertEqual((await self.client.post(f"{V1}/auth/logout")).status_code, 401)

    async def test_expired_session_is_rejected(self) -> None:
        token = await self.token()
        async with self.Session.begin() as session:
            await session.execute(
                update(AuthSession).values(
                    expires_at=naive_now() - timedelta(seconds=1)
                )
            )
        response = await self.client.get(f"{V1}/me", headers=self.bearer(token))
        self.assertEqual(response.status_code, 401)

    async def test_use_renews_a_session_not_used_for_a_while(self) -> None:
        token = await self.token()
        old = naive_now() - SESSION_RENEW_AFTER - timedelta(minutes=5)
        async with self.Session.begin() as session:
            await session.execute(
                update(AuthSession).values(
                    last_used_at=old, expires_at=old + SESSION_TTL
                )
            )
        response = await self.client.get(f"{V1}/me", headers=self.bearer(token))
        self.assertEqual(response.status_code, 200)
        async with self.Session() as session:
            row = await session.scalar(select(AuthSession))
        self.assertGreater(
            row.expires_at, naive_now() + SESSION_TTL - timedelta(minutes=1)
        )
        self.assertGreater(row.last_used_at, old + timedelta(minutes=5))

    async def test_recent_use_does_not_write(self) -> None:
        token = await self.token()
        async with self.Session() as session:
            before = await session.scalar(select(AuthSession))
        await self.client.get(f"{V1}/me", headers=self.bearer(token))
        async with self.Session() as session:
            after = await session.scalar(select(AuthSession))
        self.assertEqual(before.last_used_at, after.last_used_at)
        self.assertEqual(before.expires_at, after.expires_at)

    async def test_login_drops_expired_sessions(self) -> None:
        await self.token()
        async with self.Session.begin() as session:
            await session.execute(
                update(AuthSession).values(expires_at=naive_now() - timedelta(days=1))
            )
        await self.token()
        self.assertEqual(await self.session_count(), 1)

    async def test_failed_logins_lock_out_even_the_right_password(self) -> None:
        for _ in range(FREE_ATTEMPTS):
            self.assertEqual((await self.login("wrong")).status_code, 401)
        self.assertEqual((await self.login("wrong")).status_code, 401)
        response = await self.login()
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["error"]["code"], "rate_limited")
        retry_after = int(response.headers["retry-after"])
        self.assertGreater(retry_after, 0)
        self.assertEqual(
            response.json()["error"]["details"]["retryAfterSeconds"], retry_after
        )
        self.assertEqual(await self.session_count(), 0)

    async def test_a_successful_login_resets_the_count(self) -> None:
        for _ in range(FREE_ATTEMPTS):
            await self.login("wrong")
        self.assertEqual((await self.login()).status_code, 200)
        for _ in range(FREE_ATTEMPTS):
            self.assertEqual((await self.login("wrong")).status_code, 401)


class TestChangePassword(AuthCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        await sync_admin_user(self.settings)
        self.token_a = await self.token()
        self.token_b = await self.token()

    async def change(self, **body: object) -> httpx.Response:
        return await self.client.put(
            f"{V1}/me/password",
            headers=self.bearer(self.token_a),
            json={"currentPassword": PASSWORD, "newPassword": "a new password", **body},
        )

    async def test_changes_the_password_and_keeps_other_sessions(self) -> None:
        response = await self.change()
        self.assertEqual(response.json(), {"ok": True, "signedOutSessions": 0})
        self.assertEqual((await self.login()).status_code, 401)
        self.assertEqual((await self.login("a new password")).status_code, 200)
        self.assertEqual(
            (
                await self.client.get(f"{V1}/me", headers=self.bearer(self.token_b))
            ).status_code,
            200,
        )
        user = (await self.users())[0]
        self.assertTrue(verify_password(user.password_hash, "a new password"))

    async def test_can_sign_out_other_sessions(self) -> None:
        response = await self.change(signOutOtherSessions=True)
        self.assertEqual(response.json()["signedOutSessions"], 1)
        self.assertEqual(
            (
                await self.client.get(f"{V1}/me", headers=self.bearer(self.token_a))
            ).status_code,
            200,
        )
        self.assertEqual(
            (
                await self.client.get(f"{V1}/me", headers=self.bearer(self.token_b))
            ).status_code,
            401,
        )

    async def test_wrong_current_password_changes_nothing(self) -> None:
        response = await self.change(currentPassword="not it")
        self.assertEqual(response.status_code, 400)
        error = response.json()["error"]
        self.assertEqual(error["code"], "validation_error")
        self.assertEqual(error["details"][0]["path"], "body.currentPassword")
        self.assertEqual((await self.login()).status_code, 200)

    async def test_short_new_password_is_rejected(self) -> None:
        self.assertEqual((await self.change(newPassword="short")).status_code, 400)

    async def test_needs_a_session(self) -> None:
        response = await self.client.put(
            f"{V1}/me/password",
            json={"currentPassword": PASSWORD, "newPassword": "a new password"},
        )
        self.assertEqual(response.status_code, 401)


PUBLIC_ROUTES = {
    ("get", f"{V1}/server"),
    ("post", f"{V1}/auth/login"),
    ("get", f"{V1}/mcp-oauth/callback"),
    ("get", f"{V1}/openapi.json"),
}


class TestEveryRouteNeedsASession(AuthCase):
    async def test_every_other_v1_route_is_unauthorized_without_a_session(self) -> None:
        document = (await self.client.get(f"{V1}/openapi.json")).json()
        checked = 0
        for path, operations in document["paths"].items():
            for method in operations:
                if (method, f"{V1}{path}") in PUBLIC_ROUTES or (
                    method,
                    path,
                ) in PUBLIC_ROUTES:
                    continue
                checked += 1
                url = path if path.startswith(V1) else V1 + path
                response = await self.client.request(
                    method, url.replace("{", "").replace("}", "")
                )
                self.assertEqual(
                    (response.status_code, response.json()["error"]["code"]),
                    (401, "unauthorized"),
                    f"{method.upper()} {path}",
                )
        self.assertGreater(checked, 20)
