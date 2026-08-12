"""
Streamlit Dashboard — Voice Agent Control Center

Lets you:
  1. Test the full agent pipeline (LLM + RAG + tools) via TEXT chat,
     with zero telephony cost — great for development & demos.
  2. Manage the knowledge base (add FAQs, re-ingest docs).
  3. Monitor call logs, orders, appointments, and escalations.

Run with:  streamlit run dashboard/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from app.business import mock_crm
from app.orchestrator.agent import get_agent_response
from app.rag.vector_store import get_knowledge_base

st.set_page_config(page_title="Voice Agent Dashboard", page_icon="🎧", layout="wide")

mock_crm.init_db(seed=True)

st.title("🎧 Voice Agent — Control Center")
st.caption("Customer service voice agent · Groq LLM · RAG · Twilio · ElevenLabs · Deepgram")

tab_chat, tab_kb, tab_calls, tab_business = st.tabs(
    ["💬 Test Agent (Text)", "📚 Knowledge Base", "📞 Call Logs", "🗂️ Business Data"]
)

# ---------------------------------------------------------------------------
# TAB 1: Test Agent via text chat (simulates the voice pipeline, free & instant)
# ---------------------------------------------------------------------------
with tab_chat:
    st.subheader("Chat with the agent (text-mode simulation)")
    st.caption(
        "This runs the exact same Agent Orchestrator, RAG, and business tools "
        "used on real phone calls — just skipping STT/TTS so you can test for free."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "test_call_sid" not in st.session_state:
        st.session_state.test_call_sid = "TEST-CALL-001"

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🔄 Reset conversation"):
            st.session_state.chat_history = []
            st.session_state.test_call_sid = f"TEST-CALL-{pd.Timestamp.now().value}"
            st.rerun()

    for role, msg in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(msg)

    user_input = st.chat_input("Try: 'What's the status of order ORD-1001?' or 'What's your return policy?'")
    if user_input:
        st.session_state.chat_history.append(("user", user_input))
        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = get_agent_response(
                    st.session_state.test_call_sid, "+1-555-TEST", user_input
                )
            st.write(reply)
        st.session_state.chat_history.append(("assistant", reply))

    with st.expander("💡 Try these example queries"):
        st.markdown("""
        - "What's the status of order ORD-1002?"
        - "What's your return policy?"
        - "I want to book a device repair appointment for tomorrow at 3pm, my name is Alex"
        - "This is ridiculous, I want to speak to a human right now"
        - "How long does the battery last on the smart watch?"
        """)

# ---------------------------------------------------------------------------
# TAB 2: Knowledge base management (RAG)
# ---------------------------------------------------------------------------
with tab_kb:
    st.subheader("Company Knowledge Base (RAG)")
    kb = get_knowledge_base()
    st.metric("Indexed chunks in vector store", kb.count())

    st.markdown("#### Add a new FAQ entry")
    with st.form("add_faq_form"):
        q = st.text_input("Question")
        a = st.text_area("Answer")
        submitted = st.form_submit_button("Add to knowledge base")
        if submitted and q and a:
            kb.add_faq(q, a)
            st.success(f"Added FAQ: '{q}'")
            st.rerun()

    st.markdown("#### Test retrieval")
    test_query = st.text_input("Search the knowledge base directly")
    if test_query:
        results = kb.search(test_query, top_k=3)
        for r in results:
            st.markdown(f"**{r['title']}** (relevance: {r['score']:.2f})")
            st.text(r["content"])
            st.divider()

    st.markdown("#### Re-ingest from `data/knowledge_base.md`")
    if st.button("Re-run ingestion (reset & reload file)"):
        count = kb.ingest_markdown_file("data/knowledge_base.md", reset=True)
        st.success(f"Re-ingested {count} chunks.")

# ---------------------------------------------------------------------------
# TAB 3: Call logs
# ---------------------------------------------------------------------------
with tab_calls:
    st.subheader("Call Logs")
    logs = mock_crm.get_all_call_logs()
    if logs:
        df = pd.DataFrame(logs)
        st.dataframe(df, use_container_width=True)
        selected = st.selectbox("View full transcript for call_sid:", [l["call_sid"] for l in logs])
        if selected:
            record = next(l for l in logs if l["call_sid"] == selected)
            st.text_area("Transcript", record.get("transcript", ""), height=200)
    else:
        st.info("No calls logged yet. Calls appear here once your Twilio number receives real traffic.")

# ---------------------------------------------------------------------------
# TAB 4: Business data (orders, appointments, escalations)
# ---------------------------------------------------------------------------
with tab_business:
    st.subheader("Business Tools Layer — Mock CRM Data")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 📦 Orders")
        orders = mock_crm.get_all_orders()
        st.dataframe(pd.DataFrame(orders), use_container_width=True, hide_index=True)

    with c2:
        st.markdown("##### 📅 Appointments")
        appts = mock_crm.get_all_appointments()
        if appts:
            st.dataframe(pd.DataFrame(appts), use_container_width=True, hide_index=True)
        else:
            st.info("No appointments booked yet.")

    with c3:
        st.markdown("##### 🚨 Escalations")
        escalations = mock_crm.get_all_escalations()
        if escalations:
            st.dataframe(pd.DataFrame(escalations), use_container_width=True, hide_index=True)
        else:
            st.info("No escalations logged yet.")
