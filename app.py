import streamlit as st

st.set_page_config(
    page_title="Matzoh Tracker AI",
    page_icon="🥯",
    layout="wide"
)

st.title("Matzoh Tracker AI Web Dashboard")
st.markdown("""
Welcome to the **Matzoh Tracker AI System**.

This system uses multiple CCTV cameras and a custom Roboflow YOLO model to dynamically track matzoh production across a long rolling table.

### Features:
* **Upload & Calibrate**: Upload your 4 camera angles and map them to a unified Bird's-Eye View (BEV) room map.
* **Dashboard**: Analyze the video feeds to get real-time employee output counts and track dough lifecycle (New, Rework, Waste) using ByteTrack.
* **Project Overview**: Review the architecture, sticky-ID logic, and next steps for the project.

Please use the sidebar to navigate through the application.
""")
