import streamlit as st
import requests

# -------------------------------
# Page Config
# -------------------------------

st.set_page_config(
    page_title="BDU AI Assistant",
    page_icon="🎓",
    layout="wide"
)

# -------------------------------
# Sidebar
# -------------------------------

st.sidebar.image(
    "https://www.bdu.ac.in/forms/logo/emp-png.png",
    width=150
)

st.sidebar.title("Bharathidasan University")

st.sidebar.markdown("""
**📍 Address**

Bharathidasan University  
Palkalaiperur Campus  
Tiruchirappalli – 620024  
Tamil Nadu, India  

**📞 Phone**  
+91 431 2407071  

**📧 Email**  
registrar@bdu.ac.in  

**🌐 Website**  
https://www.bdu.ac.in
""")

st.sidebar.markdown("---")
st.sidebar.info("This chatbot provides information about Bharathidasan University.")

# -------------------------------
# Header
# -------------------------------

col1, col2 = st.columns([1,5])

with col1:
    st.image(
        "https://www.bdu.ac.in/forms/logo/emp-png.png",
        width=80
    )

with col2:
    st.title("Bharathidasan University AI Assistant")
    st.caption("Ask about departments, courses, hostels, fees and facilities")

st.divider()

# -------------------------------
# Chat State
# -------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------------------
# Show chat history
# -------------------------------

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# -------------------------------
# Chat Input
# -------------------------------

question = st.chat_input("Ask about Bharathidasan University...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching university information..."):

            try:

                res = requests.post(
                    "http://localhost:8000/chat",
                    json={"question": question}
                )

                answer = res.json()["answer"]

            except:
                answer = "⚠️ Unable to connect to the server."

            st.write(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

# -------------------------------
# Footer
# -------------------------------

st.divider()

st.caption(
"""
© Bharathidasan University Assistant  
Developed for academic information assistance.
"""
)