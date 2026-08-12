"""
Tools available to the Agent Orchestrator (the "LLM Reasoning Engine" box
in the architecture diagram). Each tool maps to a real capability:
knowledge base lookup (RAG), order status, appointment booking, and
escalation to a human agent.
"""
from langchain_core.tools import tool

from app.business import mock_crm
from app.rag.vector_store import get_knowledge_base


@tool
def search_knowledge_base(query: str) -> str:
    """Search the company FAQ / knowledge base for an answer to a customer's
    question about shipping, returns, warranty, payments, account issues,
    product support, store hours, cancellations, or loyalty program.
    Use this FIRST for any general question before saying you don't know."""
    kb = get_knowledge_base()
    hits = kb.search(query, top_k=3)
    if not hits:
        return "No relevant information found in the knowledge base."
    formatted = "\n\n".join(f"[{h['title']}]\n{h['content']}" for h in hits)
    return formatted


@tool
def check_order_status(order_id: str) -> str:
    """Look up the status of a customer's order by order ID (e.g. ORD-1001).
    Returns the item, current status (Processing/Shipped/Delivered), and ETA."""
    result = mock_crm.get_order_status(order_id)
    if not result["found"]:
        return result["message"]
    return (
        f"Order {result['order_id']}: {result['item']} — status: {result['status']}, "
        f"expected: {result['eta']}."
    )


@tool
def schedule_appointment(customer_name: str, service: str, slot_time: str, customer_phone: str = "unknown") -> str:
    """Book an appointment for a customer. Requires customer_name, the
    service they want (e.g. 'device repair', 'consultation'), and a
    slot_time (e.g. '2026-08-05 10:00 AM'). customer_phone is optional and
    will be filled in automatically from the call context when available."""
    result = mock_crm.book_appointment(customer_phone, customer_name, service, slot_time)
    return (
        f"Appointment confirmed! ID: {result['appointment_id']}, "
        f"service: {result['service']}, time: {result['slot_time']}."
    )


@tool
def escalate_to_human(reason: str, customer_phone: str = "unknown", transcript_snippet: str = "") -> str:
    """Escalate / route the call to a human agent when the issue is too
    complex, sensitive (e.g. billing disputes, complaints, legal matters),
    or the customer explicitly asks to speak to a person."""
    result = mock_crm.log_escalation(customer_phone, reason, transcript_snippet)
    return (
        f"I've escalated this to a human agent (ticket {result['escalation_id']}). "
        f"Someone will follow up with you shortly."
    )


ALL_TOOLS = [search_knowledge_base, check_order_status, schedule_appointment, escalate_to_human]
