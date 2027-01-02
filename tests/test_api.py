import io

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["application"] == "ClauseIQ"
    assert data["status"] == "running"


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_ask_rejects_unsupported_file(client):

    response = client.post(
        "/ask",
        params={"question": "What is the payment amount?"},
        files={
            "file": (
                "contract.txt",
                io.BytesIO(b"Sample contract"),
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_summarize_rejects_unsupported_file(client):

    response = client.post(
        "/summarize",
        files={
            "file": (
                "contract.txt",
                io.BytesIO(b"Sample contract"),
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_extract_clauses_rejects_unsupported_file(client):

    response = client.post(
        "/extract-clauses",
        files={
            "file": (
                "contract.txt",
                io.BytesIO(b"Sample contract"),
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_analyze_risks_rejects_unsupported_file(client):

    response = client.post(
        "/analyze-risks",
        files={
            "file": (
                "contract.txt",
                io.BytesIO(b"Sample contract"),
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_compare_rejects_unsupported_file(client):

    response = client.post(
        "/compare",
        files={
            "file1": (
                "contract.txt",
                io.BytesIO(b"Contract one"),
                "text/plain"
            ),
            "file2": (
                "contract2.txt",
                io.BytesIO(b"Contract two"),
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_empty_file_rejected(client):

    response = client.post(
        "/summarize",
        files={
            "file": (
                "contract.pdf",
                io.BytesIO(b""),
                "application/pdf"
            )
        }
    )

    assert response.status_code == 400