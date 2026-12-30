import json
import sqlite3
from contextlib import closing

import pytest
from langchain_core.messages import SystemMessage

from app.agents.idol_agent import build_agent
from app.api import chats
from app.db import chat_store, connection
from app.services import chat_service, idol_service


def sse_events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] == "text/event-stream"
    events = []
    for block in response.text.replace("\r\n", "\n").split("\n\n"):
        fields = {}
        for line in block.splitlines():
            key, _, value = line.partition(":")
            if key in {"event", "data"}:
                fields[key] = value.lstrip()
        if fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


@pytest.mark.parametrize("suffix", ["", "/stream"], ids=["normal", "stream"])
@pytest.mark.parametrize(
    "authorized,idol,message,status",
    [(False, 1, "안녕!", 401), (True, 999, "안녕!", 404), (True, 1, "", 422), (True, 1, "   ", 422)],
    ids=["no-token", "missing-idol", "empty", "spaces"],
)
def test_rejected_request(client, login, model, suffix, authorized, idol, message, status):
    headers = login("fan-a") if authorized else {}
    response = client.post(f"/chats/{idol}/messages{suffix}", headers=headers, json={"message": message})
    assert response.status_code == status
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["detail"]
    assert model.calls == []


def test_greeting_events(client, login, model):
    response = client.post("/chats/1/messages/stream", headers=login("fan-a"), json={"message": "안녕!"})
    assert sse_events(response) == [
        ("text_chunk", {"text": "반가"}),
        ("text_chunk", {"text": "워!"}),
        ("done", {"image_url": None}),
    ]
    assert len(model.calls) == 1


def test_photo_events(client, login, photo_steps, monkeypatch, tmp_path):
    # TestClient는 응답을 모아서 반환하므로 서버에서 안내 이벤트를 만드는 시점을 기록한다.
    original_event = chats.ServerSentEvent

    def record_event(*, event, data):
        if event == "status":
            photo_steps.append("status")
        return original_event(event=event, data=data)

    monkeypatch.setattr(chats, "ServerSentEvent", record_event)
    response = client.post(
        "/chats/1/messages/stream", headers=login("fan-a"), json={"message": "무대 뒤 사진 한 장 보내 줘"}
    )
    assert sse_events(response) == [
        ("status", {"message": "사진을 그리고 있습니다"}),
        ("text_chunk", {"text": "사진"}),
        ("text_chunk", {"text": " 왔어!"}),
        ("done", {"image_url": "/photos/test-photo.png"}),
    ]
    assert photo_steps == ["status", "generate"]
    photo = client.get("/photos/test-photo.png")
    assert photo.status_code == 200
    assert photo.content == (tmp_path / "photos" / "test-photo.png").read_bytes()


@pytest.mark.parametrize("suffix", ["", "/stream"], ids=["normal", "stream"])
def test_saved_conversations_are_private(client, login, db_path, model, suffix):
    fans = [(name, login(name), message) for name, message in [("fan-a", "나는 피아노"), ("fan-b", "나는 수영")]]
    history_url = "/chats/1/messages"
    expected_rows = []
    for username, headers, message in fans:
        response = client.post(history_url + suffix, headers=headers, json={"message": message})
        assert response.status_code == 200
        if suffix:
            events = sse_events(response)
            assert events[-1] == ("done", {"image_url": None})
            reply = "".join(data["text"] for name, data in events if name == "text_chunk")
        else:
            reply = response.json()["reply"]
        assert reply == message + " 들었어!"
        expected_rows.append((username, 1, message, reply))

    assert len(model.calls) == 2
    with closing(sqlite3.connect(db_path)) as db:
        rows = db.execute(
            "SELECT username, idol_number, message, reply FROM chat_turns "
            "JOIN users USING (user_number) ORDER BY username"
        ).fetchall()
    assert rows == expected_rows

    for (_, headers, message), (_, _, _, reply) in zip(fans, expected_rows, strict=True):
        response = client.get(history_url, headers=headers)
        assert response.status_code == 200
        assert response.json()["items"] == [{"message": message, "reply": reply, "image_url": None}]


def test_model_sees_only_this_fans_history_with_this_idol(login, model):
    login("fan-a")
    login("fan-b")
    with closing(connection.open_connection()) as db:
        users = dict(db.execute("SELECT username, user_number FROM users"))
        with db:
            chat_store.add_turn(db, users["fan-a"], 1, "A의 피아노", "연습 잘해!", None)
            chat_store.add_turn(db, users["fan-b"], 1, "B의 수영", "수영 잘해!", None)
            chat_store.add_turn(db, users["fan-a"], 2, "2번과 비밀", "둘만의 약속", None)
        question = "우리 아까 무슨 얘기 했지?"
        chat_service.send_message(build_agent(model, 4), db, users["fan-a"], idol_service.find_idol(db, 1), question)

    (messages,) = model.calls
    assert [(m.type, m.text) for m in messages if not isinstance(m, SystemMessage)] == [
        ("human", "A의 피아노"),
        ("ai", "연습 잘해!"),
        ("human", question),
    ]
    for foreign_text in ["B의 수영", "수영 잘해!", "2번과 비밀", "둘만의 약속"]:
        assert all(foreign_text not in message.text for message in messages)
