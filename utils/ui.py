# utils/ui.py

import streamlit as st

def colored_header(text):
    st.markdown(
        f"""
        <div style="
            background:#A8C3A1;
            color:white;
            padding:12px;
            border-radius:10px;
            font-size:24px;
            font-weight:bold;
            margin-bottom:10px;
        ">
            {text}
        </div>
        """,
        unsafe_allow_html=True
    )