import uuid

import pytest

from tests.api.conftest import ALICE_TOKEN, create_job, media_item


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": f"Basic {ALICE_TOKEN}"},
        {"Authorization": ALICE_TOKEN},
        {"Authorization": "Bearer "},
    ],
)
@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/sessions"), ("post", "/sessions"), ("get", f"/jobs/{uuid.uuid4()}"),
     ("post", f"/jobs/{uuid.uuid4()}/media")],
)
def test_missing_or_unknown_token_is_401(client, headers, method, path):
    response = client.request(method, path, headers=headers, json={"items": [media_item()]})
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_health_needs_no_token(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_other_users_job_is_404_like_a_missing_one(client, alice, bob):
    job_id = create_job(client, alice, media_item())

    other = client.get(f"/jobs/{job_id}", headers=bob)
    missing = client.get(f"/jobs/{uuid.uuid4()}", headers=bob)
    assert other.status_code == missing.status_code == 404
    assert other.json() == missing.json()


def test_other_user_cannot_upload_media(client, alice, bob, publisher):
    job_id = create_job(client, alice, media_item())
    response = client.post(
        f"/jobs/{job_id}/media", headers=bob, files={"file": ("a.mp4", b"data", "video/mp4")}
    )
    assert response.status_code == 404
    assert publisher.messages == []


@pytest.mark.parametrize("job_id", ["not-a-uuid", "123"])
def test_malformed_job_id_is_404(client, alice, job_id):
    assert client.get(f"/jobs/{job_id}", headers=alice).status_code == 404
