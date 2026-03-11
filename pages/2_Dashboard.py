import streamlit as st
import pandas as pd
import os
import subprocess

st.set_page_config(page_title="Analytics Dashboard", page_icon="📊", layout="wide")

st.title("Employee Output Dashboard")

st.markdown("""
Run the AI pipeline (YOLOv11 + ByteTrack) to analyze the videos and update the dashboard.
""")

col1, col2 = st.columns([1, 3])

upload_dir = "uploaded_videos"
vids = [
    os.path.join(upload_dir, "cam1.mp4"),
    os.path.join(upload_dir, "cam2.mp4"),
    os.path.join(upload_dir, "cam3.mp4"),
    os.path.join(upload_dir, "cam4.mp4")
]

# Fallback to Downloads folder if not uploaded
if not all(os.path.exists(v) for v in vids):
    vids = [
        "../Downloads/cam1_rolling_table_1.mp4",
        "../Downloads/cam2_rolling_table_2.mp4",
        "../Downloads/cam3_rolling_table_3.mp4",
        "../Downloads/cam4_rolling_table_4.mp4"
    ]

with col1:
    st.markdown("### Controls")
    demo_mode = st.checkbox("Demo Mode (60s only)", value=True)
    if st.button("Run Full Analysis"):
        with st.spinner("Analyzing videos via Roboflow YOLO Model..."):
            cmd = ["python", "run.py", "--videos"] + vids
            if demo_mode:
                cmd.append("--demo")
            subprocess.run(cmd)
            st.success("Analysis Complete!")

with col2:
    st.markdown("### Output Statistics")
    if os.path.exists("output/summary.csv"):
        df_summary = pd.read_csv("output/summary.csv")
        st.dataframe(df_summary, use_container_width=True)
        
        if not df_summary.empty and "worker_id" in df_summary.columns:
            st.bar_chart(df_summary.set_index("worker_id"))
    else:
        st.info("No summary data found. Click 'Run Full Analysis' to start.")

st.divider()

st.header("Video Outputs")
v1, v2 = st.columns(2)

with v1:
    st.subheader("Bird's Eye View (BEV)")
    if os.path.exists("output/bev_video.mp4"):
        st.video("output/bev_video.mp4")
    else:
        st.write("BEV video not available yet.")

with v2:
    st.subheader("Camera Grid View")
    if os.path.exists("output/grid_video.mp4"):
        st.video("output/grid_video.mp4")
    else:
        st.write("Grid video not available yet.")
