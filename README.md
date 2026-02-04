🎾 PickleVision: AI Referee & DRS
Official Decision Review System for Pickleball using Computer Vision

PickleVision is a specialized AI tool designed to resolve "In vs. Out" court disputes. By leveraging the YOLOv8 architecture, the system tracks the pickleball trajectory and automatically generates a 0.5x slow-motion replay of the impact moment.

🚀 Technical Highlights
Computer Vision: Uses YOLOv8 for high-speed object detection and tracking.

Dynamic Time-Warping: Implemented a custom frame-duplication algorithm to create a 0.5x slow-motion "Referee Review" effect at the moment of impact.

Automated Officiating: Uses OpenCV's pointPolygonTest to determine ball placement relative to court boundaries.

Performance Optimized: Processes video at 640p to ensure quick turnaround times (approx. 30s) on standard hardware.

🛠️ Tech Stack
Backend: Python / Flas

AI/ML: Ultralytics YOLOv8 / OpenCV

Frontend: HTML5 / Bootstrap 5 (Pickleball Branded UI)# PickleVision-AI-Referee
Pickleball  review and decision making system

💻 Installation
Bash
git clone https://github.com/YOUR_USERNAME/PickleVision-AI-Referee.git
pip install -r requirements.txt
python app.py 
