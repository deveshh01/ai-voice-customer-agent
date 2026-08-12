"""
Basic tests for the business layer and RAG retrieval.
LLM-dependent agent tests are skipped if GROQ_API_KEY is not configured,
so this suite can run in CI without paid/free API keys present.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app.business import mock_crm


@pytest.fixture(scope="module", autouse=True)
def setup_db(tmp_path_factory=None):
    mock_crm.init_db(seed=True)
    yield


def test_get_order_status_found():
    result = mock_crm.get_order_status("ORD-1001")
    assert result["found"] is True
    assert result["item"] == "Wireless Headphones"


def test_get_order_status_not_found():
    result = mock_crm.get_order_status("ORD-9999")
    assert result["found"] is False


def test_book_appointment():
    result = mock_crm.book_appointment("+15550001111", "Jane Doe", "Consultation", "2026-08-10 10:00 AM")
    assert result["status"] == "Confirmed"
    assert result["appointment_id"].startswith("APT-")


def test_log_escalation():
    result = mock_crm.log_escalation("+15550001111", "Billing dispute", "customer said charged twice")
    assert result["status"] == "Routed to human agent"
    assert result["escalation_id"].startswith("ESC-")


@pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="Requires GROQ_API_KEY for live LLM test")
def test_agent_response_smoke():
    from app.orchestrator.agent import get_agent_response
    reply = get_agent_response("TEST-SID", "+15550000000", "What is your return policy?")
    assert isinstance(reply, str)
    assert len(reply) > 0
