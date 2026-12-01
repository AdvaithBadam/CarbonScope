import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from backend.app.main import PDF_DIR, ROOT, create_app
from backend.app.services import ChatService


def call(app, method, path, **kwargs):
    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send())


def test_health_docs_and_cors():
    app = create_app()
    assert call(app, "GET", "/health").json() == {"status": "ok"}
    assert "/screen" in call(app, "GET", "/openapi.json").json()["paths"]
    response = call(app, "OPTIONS", "/chat", headers={
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    })
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_source_pdf():
    app = create_app()
    pdf = next(PDF_DIR.glob("*.pdf"))
    response = call(app, "GET", f"/documents/{pdf.name}")
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
    assert call(app, "GET", "/documents/.env").status_code == 404


def test_chat_forwards_history_and_preserves_citations():
    def query(question, history):
        assert question == "Which methodology?"
        assert history == [{"role": "user", "content": "Forestry"}]
        return {"answer": "Example [1]", "grounded": True, "confidence": 0.6, "sources": [
            {"n": 1, "source_file": "example.pdf", "page": 3, "score": 0.6, "preview": "Example"}
        ]}

    service = ChatService()
    service.pipeline = SimpleNamespace(query=query)
    response = call(create_app(chat=service), "POST", "/chat", json={
        "question": " Which methodology? ", "history": [{"role": "user", "content": "Forestry"}],
    })
    assert response.status_code == 200
    assert response.json()["sources"][0]["page"] == 3


@pytest.mark.parametrize("body", [
    {"question": " "}, {"question": "ok", "history": [{"role": "system", "content": "bad"}]},
])
def test_invalid_chat_request(body):
    assert call(create_app(), "POST", "/chat", json=body).status_code == 422


def test_chat_failure_does_not_expose_provider_details():
    def query(*args, **kwargs):
        raise RuntimeError("private provider diagnostics")

    service = ChatService()
    service.pipeline = SimpleNamespace(query=query)
    response = call(create_app(chat=service), "POST", "/chat", json={"question": "Forestry?"})
    assert response.status_code == 502
    assert "private" not in response.text


def test_screen_preserves_complete_result():
    parcel = json.loads((ROOT / "ml/tests/fixtures/sample_parcel_1km2.geojson").read_text())
    result = {
        "status": "ok", "parcel": {"geometry": parcel["geometry"]}, "traffic_light": "orange",
        "feedback": {}, "rules": {}, "scoring": {}, "data_quality": {}, "limitations": [],
        "disclaimers": ["Pre-screening only"], "meta": {"year": 2024}, "landcover": {},
    }

    def screen(request):
        assert request.geojson == parcel
        return result

    response = call(create_app(screen=screen), "POST", "/screen", json={"geojson": parcel})
    assert response.status_code == 200
    assert response.json() == result


def test_real_ml_validation_and_missing_model(monkeypatch, tmp_path):
    from ml.carbonscope_ml import screening

    monkeypatch.setattr(screening, "DEFAULT_MODEL_PATH", tmp_path / "absent.joblib")
    app = create_app()
    invalid = call(app, "POST", "/screen", json={"geojson": {"type": "Point"}})
    assert invalid.status_code == 400
    assert isinstance(invalid.json()["detail"], list)
    parcel = json.loads((ROOT / "ml/tests/fixtures/sample_parcel_1km2.geojson").read_text())
    assert call(app, "POST", "/screen", json={"geojson": parcel}).status_code == 503
