from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from shutil import copyfile

import pytest
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient
from starlette.routing import Mount

from app import main
from app.agents import image_cli
from app.core import deps
from app.core.config import PROFILES_DIR, SEOUL, Settings
from app.db import connection
from app.services import auth_service, chat_service
from tests.fakes import RecordingModel


@pytest.fixture
def model():
    return RecordingModel()


@pytest.fixture
def photo_steps() -> list[str]:
    return []


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.sqlite3"


@pytest.fixture
def client(tmp_path, db_path, model, photo_steps, monkeypatch) -> Iterator[TestClient]:
    photos = tmp_path / "photos"
    monkeypatch.setattr(connection, "DB_PATH", db_path)
    monkeypatch.setattr(main, "PHOTOS_DIR", photos)
    photo_mount = next(route for route in main.app.routes if isinstance(route, Mount) and route.name == "photos")
    monkeypatch.setattr(photo_mount, "app", StaticFiles(directory=photos, check_dir=False))

    def fake_photo(profile_name, appearance, scene) -> Path:
        photo_steps.append("generate")
        return copyfile(PROFILES_DIR / "1.png", photos / "test-photo.png")

    monkeypatch.setattr(image_cli, "generate_photo", fake_photo)
    fixed = datetime(2026, 4, 1, 14, 0, tzinfo=SEOUL)

    class FixedClock:
        @staticmethod
        def now(tz):
            return fixed.astimezone(tz)

    monkeypatch.setattr(chat_service, "datetime", FixedClock)
    monkeypatch.setattr(auth_service, "time", fixed.timestamp)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setitem(main.app.dependency_overrides, deps.get_settings, lambda: Settings.model_construct())
    monkeypatch.setitem(main.app.dependency_overrides, deps.get_model, lambda: model)
    with TestClient(main.app) as api:
        yield api


@pytest.fixture
def login(client):
    def register_and_login(username):
        credentials = {"username": username, "password": "test-password"}
        registered = client.post("/auth/register", json={**credentials, "nickname": username})
        assert registered.status_code == 201
        response = client.post("/auth/login", json=credentials)
        assert response.status_code == 200
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    return register_and_login
