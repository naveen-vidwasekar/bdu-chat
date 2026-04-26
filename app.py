import streamlit as st
import requests
from datetime import datetime

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="BDU AI Assistant",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS for better chat bubbles
st.markdown("""
    <style>
    .stChatMessage { border-radius: 15px; margin-bottom: 10px; }
    .source-link { font-size: 0.8rem; color: #666; text-decoration: none; }
    .source-link:hover { color: #800000; }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.image("https://www.bdu.ac.in/forms/logo/emp-png.png", width=150)
st.sidebar.title("BDU Assistant")

# Check Server Status
try:
    status_res = requests.get("http://localhost:8000/status", timeout=2)
    if status_res.status_code == 200:
        data = status_res.json()
        st.sidebar.success(f"● Server Online")
        st.sidebar.caption(f"Indexed Pages: {data['urls_indexed']}")
        st.sidebar.caption(f"Last Sync: {data['last_updated']}")
except:
    st.sidebar.error("○ Server Offline")

st.sidebar.markdown("""
**📍 Location**
Palkalaiperur Campus, Trichy

**📧 Contact**
registrar@bdu.ac.in

""")

if st.sidebar.button("🔄 Refresh University Data"):
    try:
        requests.post("http://localhost:8000/refresh")
        st.sidebar.info("Re-indexing started...")
    except:
        st.sidebar.error("Could not reach server.")

# -------------------------------
# Main UI Header
# -------------------------------
col1, col2 = st.columns([1, 6])
with col1:
    st.image("https://www.bdu.ac.in/forms/logo/emp-png.png", width=80)
with col2:
    st.title("Bharathidasan University Academic Assistant")
    st.caption("Real-time Academic & Campus Information System")

st.divider()

# -------------------------------
# Chat History Management
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("References"):
                for src in msg["sources"]:
                    st.markdown(f"🔗 [{src}]({src})")

# -------------------------------
# Chat Logic
# -------------------------------
question = st.chat_input("Ask about departments, courses, or administration...")

if question:
    # Display user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate Assistant Response
    with st.chat_message("assistant"):
        with st.spinner("Consulting university directory..."):
            try:
                # API Call to FastAPI
                res = requests.post(
                    "http://localhost:8000/ask",
                    json={"question": question},
                    timeout=30
                )
                
                if res.status_code == 200:
                    data = res.json()
                    answer = data["answer"]
                    sources = data.get("sources", [])

                    # Display Response
                    st.markdown(answer)
                    
                    # Display Sources
                    if sources:
                        with st.expander("Verified Sources"):
                            for url in sources:
                                st.write(f"• {url}")
                    
                    # Save to state
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer, 
                        "sources": sources
                    })
                else:
                    st.error(f"Error {res.status_code}: Could not process request.")
            
            except requests.exceptions.ConnectionError:
                st.error("⚠️ Connection Refused. Please ensure the FastAPI server is running on localhost:8000.")
            except Exception as e:
                st.error(f"⚠️ An unexpected error occurred: {e}")

# -------------------------------
# Footer
# -------------------------------
st.markdown("<br><br>", unsafe_allow_html=True)
st.divider()
st.caption("© 2026 Bharathidasan University | AI Support Module")