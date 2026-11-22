<<<<<<< HEAD
# MediaPipe Pose Extraction & Motion Replay

A computer vision pipeline built with **Python**, **OpenCV**, and **MediaPipe Holistic** to extract landmark coordinates from video keyframes, serialize them into CSV format, and reconstruct custom skeleton animations frame-by-frame.

---

## 📌 Project Overview

This project provides a lightweight motion-capture workflow:
1. **Pose & Holistic Detection**: Processes video input using Google's MediaPipe Holistic Landmarker to track human pose, face, and hands.
=======
# MediaPipe Pose Extraction + Motion Replay

---

# 📌 Project Overview
This project provides a lightweight motion-capture workflow:
1. **Pose & Holistic Detection**: Processes video input using Google's MediaPipe Holistic Landmarker(which is a combination of the Face model, Hand model and Pose Landmark Model).
>>>>>>> 45b84de204e470b2a7b43799a04034a8c5e6c66e
2. **Selective Landmark Extraction**: Captures specific frames and isolates key landmarks (arms, mouth, hands, etc.).
3. **Data Serialization**: Saves normalized landmark coordinates `(x, y)` into structured CSV files (`video_pose_data.csv`).
4. **Standalone Reconstruction & Replay**: Re-reads the serialized CSV data independently to render customizable wireframe/stick-figure animations onto a clean canvas with interactive frame-by-frame stepping.

---

## 🚀 Current Features
<<<<<<< HEAD

- [x] **MediaPipe Holistic Integration**: Tracks body pose, face mesh landmarks, and hand knuckles from MP4 video.
- [x] **Keyframe Data Extraction**: Captures landmark coordinates at specific timestamps/frame numbers.
=======
- [x] **MediaPipe Holistic Integration**: Tracks body pose, face mesh landmarks, and hand knuckles from MP4 video. (This can also be changed to a Live Web Camera)
- [x] **Keyframe Data Extraction**: Captures landmark coordinates at specific timestamps/frame numbers (Using the `s` key).
>>>>>>> 45b84de204e470b2a7b43799a04034a8c5e6c66e
- [x] **CSV Data Logging**: Exports normalized coordinates in a structured `DictReader` format for offline storage and processing.
- [x] **Custom Skeleton Renderer (`readdict.py`)**: Re-creates and draws connections (shoulders, arms, hands, mouth) onto a solid background without needing the original video or re-running the ML model.
- [x] **Interactive Frame Stepping**: Manually navigate through extracted keyframes using keyboard controls (`d` for next frame, `q` to quit).

---

## 📁 Repository Structure
<<<<<<< HEAD

=======
>>>>>>> 45b84de204e470b2a7b43799a04034a8c5e6c66e
```text
├── assets/
│   ├── dance3.mp4             # Sample input video for motion tracking
│   └── Solid_black.png        # Canvas background for skeleton re-rendering
├── holistic_landmarker.task   # MediaPipe Holistic pretrained model task
├── main.py                    # Runs landmark detection & writes coordinates to CSV
├── readdict.py                # Reads CSV and reconstructs the stick-figure animation
├── video_pose_data.csv        # Extracted landmark coordinate dataset
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```
<<<<<<< HEAD

---

## 🛠️ Getting Started

### 1. Prerequisites
- Python 3.10+
- A virtual environment (recommended)

### 2. Installation
Clone the repository and install required packages:

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

# (Optional) Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install opencv-python mediapipe numpy
```

### 3. Model Setup
Download the MediaPipe `holistic_landmarker.task` file and place it in the root directory (or ensure it matches the path in `main.py`).

---

## 🎮 How to Run

### Step 1: Extract Pose Data from Video
Run `main.py` to process the input video, detect pose landmarks, and save the coordinates into `video_pose_data.csv`:
```bash
python main.py
```

### Step 2: Re-render & Step Through Frames
Run `readdict.py` to reconstruct the skeleton on the black canvas:
```bash
python readdict.py
```

**Keyboard Controls:**
| Key | Action |
|:---:|:---|
| `d` | Advance to the next frame |
| `q` | Quit / Close window |

---

## 🗺️ Roadmap / Future Goals

This project is actively in development. Planned enhancements:
- [ ] Add previous frame stepping (`a` key) in the replay script.
- [ ] Connect full finger joints and facial expressions.
- [ ] Interpolate frames (tweening) for smooth animation between keyframes.
- [ ] Export motion capture data into 3D / animation formats (e.g., Blender, BVH, or JSON).
- [ ] Add a visual timeline / scrubber UI.

---

## 📄 License
This project is open source and available under the [MIT License](LICENSE).
=======
---

## Future Goals
This project is still in development, the goal is to use the extracted poses as a pose template for someone to follow through a live webcamera.
This will be done by comparing pose angles (NumPY)


>>>>>>> 45b84de204e470b2a7b43799a04034a8c5e6c66e
