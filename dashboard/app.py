"""Streamlit entry point. Rebuild the interactive document from the CSVs on each run."""
import streamlit as st
from streamlit.components.v1 import html
from build import render

st.set_page_config(page_title="Phân tích cảm xúc đa phương thức", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
[data-testid="stHeader"], [data-testid="stToolbar"] {display:none}
[data-testid="stMainBlockContainer"] {padding:0;max-width:none}
iframe {display:block;border:none;height:100dvh}
</style>""", unsafe_allow_html=True)
html(render(), height=900, scrolling=True)
