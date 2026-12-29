import json
import shutil
from datetime import date, timedelta
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from google.genai import types

from app import agent, config, tools
from app.main import app
from app.memory import sessions
from app.rag import policies

api = TestClient(app)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    sessions.clear()
    monkeypatch.setattr(config, "KEY", None)
    monkeypatch.setattr(tools, "TODAY", date(2026, 12, 20))
    shutil.copy(config.DATA / "orders.json", tmp_path)
    (tmp_path / "returns.json").write_text("[]")
    monkeypatch.setattr(tools, "DATA", tmp_path)


def ask(message, session="demo"):
    response = api.post("/chat", json={"session_id": session, "message": message})
    assert response.status_code == 200, response.text
    body = response.json()
    print(message, json.dumps(body, ensure_ascii=False), sep="\n")
    assert set(body) == {"answer", "session_id", "sources_used", "tools_used"}
    assert body["session_id"] == session
    return body


@pytest.mark.parametrize("message,expected,source,lookup", [
    ("What is the return policy for electronics?", "7 days", "return", False),
    ("Where is my order ORD1002?", "Priya, Running Shoes (₹3199). Shipped via BlueDart. Expected delivery on 2026-12-22", "", True),
    ("I want to return ORD1001, the earbuds don't fit well.", "unused?", "return", True),
    ("Please return my order ORD1003.", "19 days ago", "return", True),
    ("Can I return ORD1004?", "tags still attached?", "return", True),
    ("Return ORD1005 please.", "below ₹500", "return", True),
    ("Is water damage covered under warranty for my smartwatch ORD1003?",
     "Water damage and physical damage are not covered", "warranty", True),
    ("I want to return my order.", "provide your order ID", "", False),
    ("Where is ORD9999?", "not found", "", True),
    ("Who won the cricket match yesterday?", "only help with ShopEasy", "", False),
])
def test_assignment(message, expected, source, lookup):
    result = ask(message)
    assert expected in result["answer"]
    assert result["sources_used"] == ([source + "_policy.md"] if source else [])
    assert ("get_order_details" in result["tools_used"]) == lookup
    assert "create_return_request" not in result["tools_used"]
    assert json.loads((tools.DATA / "returns.json").read_text()) == []
    if source:
        assert result["sources_used"][0] in result["answer"]


def test_memory_and_duplicate():
    ask("My order ID is ORD1001.")
    assert "unused?" in ask("I want to return it.")["answer"]
    assert "order ID" in ask("Where is it?", "other")["answer"]
    assert "packaging?" in ask("Yes")["answer"]
    assert "reason" in ask("yes")["answer"]
    response = ask("Poor fit")
    assert "created" in response["answer"]
    assert "create_return_request" in response["tools_used"]
    record, = json.loads((tools.DATA / "returns.json").read_text())
    assert record["request_id"].startswith("RET-") and record["request_id"] in response["answer"]
    assert record["order_id"] == "ORD1001" and record["reason"] == "Poor fit"
    assert record["conditions"] == {"unused": True, "packaging": True}
    assert record["created_on"] == "2026-12-20"
    result = ask("Return ORD1001, unused with original packaging because of fit", "new")
    assert "already requested" in result["answer"]
    assert len(json.loads((tools.DATA / "returns.json").read_text())) == 1


@pytest.mark.parametrize("category,limit", [("electronics", 7), ("clothing", 15), ("footwear", 15)])
def test_window(category, limit):
    order = dict(status="delivered", category=category)
    facts = dict(unused=True, packaging=True, tags=True)
    for days in (-1, 0, limit, limit + 1):
        order["delivered_on"] = (tools.TODAY - timedelta(days=days)).isoformat()
        assert bool(tools.eligibility(order, facts)[0]) == (days < 0 or days > limit)
    order["delivered_on"] = tools.TODAY.isoformat()
    assert tools.eligibility(order, {})[1]
    for key in (["unused", "packaging"] if limit == 7 else ["tags"]):
        assert tools.eligibility(order, facts | {key: False})[0]


def test_pending_order_and_rejection():
    ask("Please return my order")
    assert "unused?" in ask("ORD1001")["answer"]
    assert "packaging?" in ask("yes")["answer"]
    assert "required" in ask("no")["answer"]
    assert json.loads((tools.DATA / "returns.json").read_text()) == []


def test_price():
    order = tools.get_order_details("ORD1005")
    assert tools.eligibility(order | {"price": 500}, {}) == ("", "")


def test_validation():
    assert api.get("/health").json()["status"] == "ok"
    for route in ("/docs", "/redoc", "/docs/oauth2-redirect", "/openapi.json"):
        assert api.get(route).status_code == 200
    assert api.get("/chat").status_code == 405
    for payload in ({}, {"message": "hello"}, {"session_id": "a"},
                    {"session_id": " ", "message": "hello"},
                    {"session_id": "a", "message": " "},
                    {"session_id": "a", "message": 42},
                    {"session_id": "a", "message": "a" * 2001}):
        assert api.post("/chat", json=payload).status_code == 422
    assert "unused" in tools.create_return_request("ORD1001", "fit")


def test_model_and_outage(monkeypatch):
    model = Mock()
    monkeypatch.setattr(config, "KEY", True)
    monkeypatch.setattr(agent, "client", lambda: model)
    generate = model.models.generate_content
    generate.return_value = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[
            types.Part.from_function_call(name="shipping_policy", args={})]))])
    assert "shipping_policy.md" in ask("How much do couriers charge?")["answer"]
    types.GenerateContentConfig(**generate.call_args_list[0].kwargs["config"])
    assert "Standard shipping" in generate.call_args.kwargs["contents"]
    generate.side_effect = TimeoutError()
    assert "5–7" in ask("Refunds?")["answer"]


def test_text_fallback(monkeypatch):
    monkeypatch.setattr(policies, "started", True)
    monkeypatch.setattr(policies, "index", None)
    assert "15 days" in ask("Clothing return policy")["answer"]


def test_backend():
    policies.initialize()
    print("Retrieval backend:", "FAISS" if policies.index is not None else "text")
    if policies.index is None:
        pytest.skip("MiniLM unavailable")
    assert policies.index.ntotal == len(policies.chunks)
    assert policies.index.d == 384


@pytest.mark.parametrize("question,term,topic", [
    ("How long does standard shipping take?", "3–5 business days", "shipping"),
    ("How much is express delivery?", "₹99", "shipping"),
    ("Is physical damage covered?", "not covered", "warranty"),
    ("How long does it take to get a refund?", "5–7 business days after pickup", "return"),
    ("Can I return footwear?", "15 days", "return"),
])
def test_policies(question, term, topic):
    result = ask(question)
    assert term in result["answer"]
    assert result["sources_used"] == [topic + "_policy.md"]


def test_invalid_returns():
    for order_id in ("ORD1002", "ORD1003", "ORD1004", "ORD1005", "ORD9999"):
        tools.create_return_request(order_id, "Wrong size")
    assert json.loads((tools.DATA / "returns.json").read_text()) == []


def test_corrected_id():
    assert "not found" in ask("Return ORD9999")["answer"]
    assert "unused?" in ask("ORD1001")["answer"]


def test_unique_requests():
    ask("Return ORD1001, poor fit")
    ask("yes")
    assert "created" in ask("yes")["answer"]
    assert "tags still attached?" in ask("Return ORD1004, too small")["answer"]
    assert "created" in ask("yes")["answer"]
    records = json.loads((tools.DATA / "returns.json").read_text())
    assert [r["order_id"] for r in records] == ["ORD1001", "ORD1004"]
    assert records[1]["conditions"] == {"tags": True}
    assert len({r["request_id"] for r in records}) == 2


@pytest.mark.parametrize("order_id,expected", [
    ("ORD2001", "Order not found"),
    ("ORD9999", "Order not found"),
    ("ORD1002", "not been delivered"),
    ("ORD1003", "outside the 7-day"),
    ("ORD1005", "below ₹500"),
])
def test_blocked_before_submission(order_id, expected, monkeypatch):
    submit = Mock()
    monkeypatch.setattr(tools, "create_return_request", submit)
    result = ask(f"Return {order_id}, unused with original packaging because of fit")
    assert expected in result["answer"]
    assert "get_order_details" in result["tools_used"]
    submit.assert_not_called()


def test_unknown_order_during_return():
    ask("Return ORD1001, poor fit")
    ask("yes")
    assert ask("Return ORD2001")["answer"] == "Order not found"
    assert tools.get_order_details("ORD2001") is None
    assert "Order not found" in tools.create_return_request("ORD2001", "poor fit")
    assert json.loads((tools.DATA / "returns.json").read_text()) == []


def test_independent_returns():
    assert "unused?" in ask("Return ORD1001, poor fit", "a")["answer"]
    assert "tags still attached?" in ask("Return ORD1004, too large", "b")["answer"]
    assert "packaging?" in ask("yes", "a")["answer"]
    assert "Tags must be attached" in ask("no", "b")["answer"]
    assert "created" in ask("yes", "a")["answer"]
    record, = json.loads((tools.DATA / "returns.json").read_text())
    assert record["order_id"] == "ORD1001"


def test_cancelled():
    assert "Cancelled" in tools.eligibility({"status": "cancelled"}, {})[0]


def test_shipping_and_warranty():
    shipping = ask("What is the shipping policy?")["answer"]
    for detail in ("3–5 business days", "1–2 days", "₹99", "above ₹999", "₹49"):
        assert detail in shipping
    warranty = ask("Electronics warranty?")["answer"]
    assert "1-year warranty from delivery" in warranty
    assert "Water damage and physical damage are not covered" in warranty
    refund = ask("Refund policy?")["answer"]
    assert "original payment method within 5–7 business days after pickup" in refund


def test_uncertain_condition_and_invalid_id():
    ask("Return ORD1001, poor fit")
    assert "unused?" in ask("Maybe unused")["answer"]
    assert "packaging?" in ask("yes")["answer"]
    assert "packaging?" in ask("not sure if I have the original box")["answer"]
    assert ask("Return ORD1001X")["answer"] == "Order not found"
    assert "order ID" in ask("yes")["answer"]
    assert json.loads((tools.DATA / "returns.json").read_text()) == []
