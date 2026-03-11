import streamlit as st
import os
import subprocess

st.set_page_config(page_title="Upload & Calibrate", page_icon="📹", layout="wide")

st.title("Upload Videos & Room Calibration")

st.markdown("""
Upload the 4 camera feeds that cover the length of the 36-foot rolling table.
""")

# File uploaders
col1, col2 = st.columns(2)
with col1:
    cam1 = st.file_uploader("Camera 1 (End 1 - Fingercheck)", type=["mp4", "mov", "avi"])
    cam3 = st.file_uploader("Camera 3 (Middle facing Sink)", type=["mp4", "mov", "avi"])
with col2:
    cam2 = st.file_uploader("Camera 2 (End 2 - Sink)", type=["mp4", "mov", "avi"])
    cam4 = st.file_uploader("Camera 4 (Middle facing Fingercheck)", type=["mp4", "mov", "avi"])

upload_dir = "uploaded_videos"
os.makedirs(upload_dir, exist_ok=True)

if st.button("Save Videos"):
    if all([cam1, cam2, cam3, cam4]):
        for name, file in zip(["cam1.mp4", "cam2.mp4", "cam3.mp4", "cam4.mp4"], [cam1, cam2, cam3, cam4]):
            with open(os.path.join(upload_dir, name), "wb") as f:
                f.write(file.getbuffer())
        st.success("Videos saved successfully to local storage!")
    else:
        st.warning("Please upload all 4 videos.")

st.divider()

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

st.header("Video Preview")
v1, v2 = st.columns(2)
v3, v4 = st.columns(2)

if os.path.exists(vids[0]):
    with v1:
        st.video(vids[0])
if os.path.exists(vids[1]):
    with v2:
        st.video(vids[1])
if os.path.exists(vids[2]):
    with v3:
        st.video(vids[2])
if os.path.exists(vids[3]):
    with v4:
        st.video(vids[3])

st.divider()

st.header("Room Map Calibration")
st.markdown("""
To accurately track dough across multiple cameras, the system must map each camera's perspective to a shared 2D "Bird's-Eye View" (BEV) table map.
""")

st.markdown("### Actions")
if st.button("Generate Placeholder Calibration"):
    st.info("Generating placeholder mapping using your local video files...")
    cmd = ["python", "run.py", "--calibrate", "--placeholder", "--videos"] + vids
    subprocess.run(cmd)
    st.success("Generated calibration.json! The system now has a room map reference.")

if st.button("Start Interactive Calibration"):
    st.warning("🚨 LOOK AT YOUR TASKBAR! This will open 4 separate local OpenCV windows outside of your browser. You must click the 4 corners of the table in each video window to create an exact room map.")
    cmd = ["python", "run.py", "--calibrate", "--videos"] + vids
    subprocess.Popen(cmd)
