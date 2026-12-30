import pytest
from fastapi.testclient import TestClient
from app.api import app,RECORDS,API_KEY
@pytest.fixture
def client():
    with TestClient(app) as c:
        RECORDS.clear()
        yield c
def test_health(client):
    r=client.get("/health"); assert r.status_code==200 and r.json()["status"]=="ok"
def test_search_requires_key(client):
    assert client.post("/search",json={"query":"leave"}).status_code==401
def test_top_k_validation(client):
    r=client.post("/search",headers={"X-API-Key":API_KEY},json={"query":"leave","top_k":21})
    assert r.status_code==422
def test_empty_search(client):
    r=client.post("/search",headers={"X-API-Key":API_KEY},json={"query":"leave"})
    assert r.status_code==200 and r.json()["results"]==[]
def test_upload_requires_key(client):
    r=client.post("/documents",files={"file":("p.txt",b"Leave policy","text/plain")})
    assert r.status_code==401
def test_upload_and_search(client):
    r=client.post("/documents",headers={"X-API-Key":API_KEY},files={"file":("p.txt",b"Employees receive annual leave. Managers approve requests.","text/plain")})
    assert r.status_code==200
    s=client.post("/search",headers={"X-API-Key":API_KEY},json={"query":"annual leave"})
    assert s.status_code==200 and len(s.json()["results"])>0
