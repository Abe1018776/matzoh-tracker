import streamlit as st

st.set_page_config(page_title="Project Overview & Next Steps", page_icon="📝", layout="wide")

st.title("Project Overview & Next Steps")

st.header("1. Core Architecture & Logic")
st.markdown("""
Based on the `MATZOH Project.docx` specifications, the system solves the **"Drift & Overlap"** problem natively using **Anchor Zones** and **Sticky ID logic**:

* **The Problem:** Workers naturally push dough forward and outward into their neighbor's territory. A static "square box" zone will fail because the dough will leave the box before it is finished.
* **The Solution:** The system defines small "Anchor Zones" where the Distributor places a Dough Ball. Once the YOLO model detects the Ball inside an Anchor Zone, ByteTrack assigns a permanent, sticky `Dough_ID` to that specific worker.
* **Dynamic Tracking:** As the worker rolls the dough and it stretches into a neighbor's area, the system ignores zones and strictly tracks the `Dough_ID`. The original worker retains the output credit.
* **Reworks & Waste:** If a finished sheet is returned for rework, the system uses "Wrist Proximity" (YOLOv8-Pose) to assign ownership. If a dough falls into the "Floor Polygon", it is logged as Waste.
""")

st.header("2. Benchmarking & Testing Plan")
st.markdown("""
To ensure production readiness, the system must pass four specific tests:
1. **The Neighbor Intrusion Test:** Does a worker get credit even if they push dough into another zone?
2. **The Pass-Back Test (Rework):** Does a returned sheet correctly attribute to the nearest wrist without counting as a *new* matzoh?
3. **The Ghost Test (Occlusion):** Does the `Dough_ID` remain stable if a worker stands in front of the dough for 2 seconds?
4. **Counting Accuracy:** The AI Output CSV must have a >90% match rate compared to a human-annotated ground-truth Excel sheet over a 5-minute busy period.
""")

st.divider()

st.header("3. Hardware Discussion: Overhead Camera Math at 35 Inches")
st.markdown("""
**The Constraint:** The rolling table is 36 feet (432 inches) long. The cameras can only be mounted 35 inches above the surface pointing straight down (Bird's Eye View). We must avoid heavy fisheye distortion (keeping FOV between 75° and 90°) to ensure the YOLO model performs accurately.

### Trigonometric Calculations for Base Coverage
The linear coverage width ($W$) of a camera pointing straight down is calculated using:
**$W = 2 \\times h \\times \\tan(\\theta / 2)$**
where $h$ is the mounting height (35 inches) and $\\theta$ is the horizontal Field of View (FOV).

* **90-Degree FOV (Maximum Acceptable):** $W = 2 \\times 35 \\times \\tan(45^{\\circ}) = \mathbf{70.00 \text{ inches}}$ of coverage.
* **75-Degree FOV (Low Distortion):** $W = 2 \\times 35 \\times \\tan(37.5^{\\circ}) = \mathbf{53.71 \text{ inches}}$ of coverage.

### Factoring in Overlap for Continuous Tracking
For ByteTrack to successfully hand off object IDs between camera zones without dropping tracks, a 20% overlap region is required. 

* **For 90-Degree FOV:** Effective Stride = $70 \\times (1 - 0.20) = \mathbf{56.00 \text{ inches}}$.
* **For 75-Degree FOV:** Effective Stride = $53.71 \\times (1 - 0.20) = \mathbf{42.97 \text{ inches}}$.

### Total Number of Cameras Required
To cover the entire 432-inch table: *Total Coverage = Base Width + (N - 1) × Effective Stride*

* **With 90-Degree Lenses:** $70 + (N - 1) \\times 56 \\ge 432 \\rightarrow$ **Hardware Required: 8 Cameras**
* **With 75-Degree Lenses:** $53.71 + (N - 1) \\times 42.97 \\ge 432 \\rightarrow$ **Hardware Required: 10 Cameras**

### Professional Recommendation
Mounting cameras at exactly 35 inches forces a high-density hardware setup to avoid distortion. 
1. **Camera Count:** You will need **8 to 10 cameras** depending on the specific lens FOV you choose. 
2. **System Architecture:** Processing 8-10 video streams concurrently requires significant compute (e.g., a centralized multi-GPU server or distributed NVIDIA Jetson edge nodes).
3. **Alternative:** If there is any physical flexibility, raising the mounting height to **70 inches** would double the linear coverage per camera, cutting your required hardware perfectly in half (requiring only 4-5 cameras).
""")
