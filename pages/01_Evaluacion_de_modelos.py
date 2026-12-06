import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
from benchmark_app import render_benchmark
st.set_page_config(page_title='RUL Lab | Evaluación de modelos',page_icon='📊',layout='wide')
render_benchmark()
