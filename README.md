# Appearance Rating

## Overview
This project analyzes **individual appearance** from video and **group synergy** from photos.  
- **Module 1 (Video):** Real-time scoring of smile, pose, and gaze using MediaPipe.  
- **Module 2 (Group Photo):** Multi-person detection with YOLOv8, semantic clothing color analysis with Gemini AI, and group synergy scoring (posture + color coordination).  

## Quick Start

### 1. Python Setup
```bash
pip install -r requirements.txt
```

### 2. Models
- **YOLOv8 weights**: If not already in Module2, place them there manually or let Ultralytics auto-download the required variants.  
- **MediaPipe**: Downloads automatically on first run.  

---

## How to Run

### A) Module 1 — Video Appearance Scoring

**Option 1: Run on sample video**
```bash
python Module1/main.py
```

**Option 2: Run on your own video**
```bash
python Module1/main.py --video /path/to/your_video.mp4
# (Check argparse help inside main.py for additional flags)
```
**Outputs:** Annotated frames/videos in `Module1/video_results/` plus JSON/CSV (if enabled).

---

### B) Module 2 — Group Photo Synergy

**Option 1: Run on sample group images**
```bash
python Module2/main.py --images_dir Appearance/groupPhotos
```

**Option 2: Run on a single image**
```bash
python Module2/main.py --image /path/to/group_photo.jpg
```

**Optional Web UI**
```bash
python Module2/gradio_complete.py
```

**Outputs:**  
- Crops saved in `Module2/cropped_people/` and `Module2/cropped_faces/`  
- Metrics, color summary, synergy report, and annotated images in `Module2/results/`  

---

## Features at a Glance
- **MediaPipe**: 468-point face mesh, pose & gaze estimation  
- **YOLOv8**: Person/face detection with strong multi-person support  
- **Gemini AI**: Semantic clothing color detection (names + hex codes) with background awareness  
- **Scoring**: Individual (smile, eye-contact, head pose) + Group (posture sync, color coordination)  

---

## Tips & Troubleshooting
- Missing YOLO weights? → Download the same Ultralytics YOLOv8 models referenced in code and place them in Module2/.  
- Inference too slow? → Switch to smaller YOLO models (e.g., yolov8n.pt) or use GPU (CUDA).  
- Empty color analysis? → Confirm `GEMINI_API_KEY` is set and API calls are enabled in main.py.  
- Debug installs? → Run the lightweight scripts `simple_script_for_analysis.py` or `testing_media_pipe.py`.  
