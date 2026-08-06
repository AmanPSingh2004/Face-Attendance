# Face Recognition Based Attendance System

An attendance management system that automatically identifies registered students using facial recognition and records their attendance in real time. The project eliminates manual attendance, improves accuracy, and provides an efficient solution for educational institutions.

---

## Features

- Face Detection
- Face Recognition using ArcFace Embeddings
- Automatic Attendance Marking
- Student Registration
- Real-time Camera Recognition
- Attendance Records Management
- Web-based User Interface
- High Accuracy Face Matching

---

## Tech Stack

### Programming Language
- Python

### Backend
- Flask

### Frontend
- HTML
- CSS
- JavaScript

### Computer Vision & AI
- OpenCV
- InsightFace (ArcFace)
- RetinaFace


### Other Libraries
- NumPy
- Pandas
- ONNX Runtime

---

## Project Structure

```
Face-Attendance/
│
├── static/
├── templates/
├── app.py
├── arcface_emb.py
├── retinaFace.py
├── poses_cond.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/AmanPSingh2004/Face-Attendance.git
cd Face-Attendance
```

### Create Virtual Environment

```bash
python -m venv .venv
```

Activate it:

Windows

```bash
.venv\Scripts\activate
```

Linux/Mac

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
python app.py
```

Open your browser and visit

```
http://localhost:5000
```

---

## Working

1. Register students.
2. Capture facial images.
3. Generate ArcFace embeddings.
4. Detect faces using RetinaFace.
5. Recognize faces in real time.


---

## Technologies Used

- Python
- Flask
- OpenCV
- InsightFace
- ArcFace
- RetinaFace
- ONNX Runtime
- HTML
- CSS
- JavaScript
- NumPy
- Pandas

---

## Future Improvements

- Face Anti-Spoofing
- Multiple Camera Support
- Mobile Application
- Cloud Database
- Admin Dashboard
- Attendance Analytics
- Email Notifications
- QR Code Integration

---

## Author

**Aman Pal**

GitHub: https://github.com/AmanPSingh2004

---

## License

This project is developed for learning and academic purposes.
