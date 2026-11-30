"""Run with: uv run streamlit run src/streamlit/Home.py"""
import streamlit as st

st.set_page_config(page_title='SolRight · NYC buildings', page_icon=':material/domain:', layout='wide')
page = st.navigation([
    st.Page('app_pages/shadow_simulation.py', title='Building shadows', icon=':material/wb_sunny:',
            url_path='building-shadows', help='Explore live shadows across Brooklyn buildings.'),
    st.Page('app_pages/height_impact.py', title='Height impact', icon=':material/apartment:',
            url_path='height-impact', help='Estimate how raising a building changes nearby rooftop solar and savings.'),
], position='sidebar')
st.title('SolRight')
st.caption('Protect and use the sunlight your community has')
page.run()
