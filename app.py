import streamlit as st
from chatbot import FAQBot

st.set_page_config(page_title="FAQ Chatbot", page_icon="💬", layout="centered")

st.title("💬 FAQ Chatbot — Python Basics")
st.caption("Ask a question about Python and I'll match it to the closest FAQ answer.")


@st.cache_resource
def load_bot():
    return FAQBot()


bot = load_bot()

with st.expander("See all FAQ topics I know about"):
    for q in bot.questions:
        st.markdown(f"- {q}")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything about Python basics."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Type your question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    answer, matched, score = bot.get_response(prompt)
    with st.chat_message("assistant"):
        st.markdown(answer)
        if matched:
            st.caption(f"Matched FAQ: \"{matched}\" (similarity: {score:.2f})")
    st.session_state.messages.append({"role": "assistant", "content": answer})
