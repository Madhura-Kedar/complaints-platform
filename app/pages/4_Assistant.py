import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import streamlit as st
from assistant import ask

st.set_page_config(page_title="Assistant", page_icon="💬", layout="wide")
st.title("💬 Ask your data")
st.caption("Plain English in, read-only SQL out. Only SELECT queries run.")

q = st.text_input("Your question",
                  placeholder="Which product had the most spike weeks?")

if st.button("Ask", type="primary") and q:
    with st.spinner("Thinking..."):
        try:
            sql, df, err = ask(q)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    if err:
        st.error(err)
    elif "message" in df.columns:
        st.info(df["message"].iloc[0])
    else:
        st.dataframe(df, hide_index=True, width="stretch")

    with st.expander("Show SQL used"):
        st.code(sql, language="sql")