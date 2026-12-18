import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import streamlit as st
from assistant import ask

MAX_QUESTIONS = 5

st.set_page_config(page_title="Assistant", page_icon="💬", layout="wide",
                   initial_sidebar_state="collapsed")
st.title("💬 Ask your data")
st.caption("Plain English in, read-only SQL out. Only SELECT queries run. "
           f"Demo limit: {MAX_QUESTIONS} questions per session.")

if "asked" not in st.session_state:
    st.session_state.asked = 0

q = st.text_input("Your question",
                  placeholder="Which product had the most spike weeks?")

if st.button("Ask", type="primary") and q:
    if st.session_state.asked >= MAX_QUESTIONS:
        st.info("Demo limit reached for this session. "
                "See the README for the full test results.")
        st.stop()
    st.session_state.asked += 1

    with st.spinner("Thinking..."):
        try:
            sql, df, err = ask(q)
        except Exception as e:
            st.error("The assistant is unavailable right now "
                     "(the free API quota may be used up). Please try later.")
            st.stop()

    if err:
        st.error(err)
    elif "message" in df.columns:
        st.info(df["message"].iloc[0])
    else:
        st.dataframe(df, hide_index=True, width="stretch")

    with st.expander("Show SQL used"):
        st.code(sql, language="sql")

st.caption(f"Questions used this session: {st.session_state.asked}/{MAX_QUESTIONS}")