import os
import cv2
import numpy as np
from flask import Flask, render_template, request, url_for
from ultralytics import YOLO
from collections import deque
import time

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the AI model (YOLOv8 nano is fastest for web apps)
model = YOLO('yolov8n.pt')

def get_court_polygon(frame):
    """Detects court lines to establish the 'In/Out' boundary."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (640, int(640 * (h/w))))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Mask for white lines
    mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 40, 255]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.array([[w*0.1, h*0.95], [w*0.9, h*0.95], [w*0.75, h*0.4], [w*0.25, h*0.4]], dtype=np.int32)
    largest = max(contours, key=cv2.contourArea)
    pts = cv2.convexHull(largest)[:, 0, :]
    sx, sy = w / 640, h / (640 * (h/w))
    return np.array([[int(p[0]*sx), int(p[1]*sy)] for p in pts], dtype=np.int32)

def process_video_picklevision(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # SPEED OPTIMIZATION: Process at 640p resolution
    target_w = 640
    target_h = int(h * (640 / w))
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'avc1'), fps, (target_w, target_h))

    ret, first_frame = cap.read()
    if not ret: return {"status": "ERROR"}
    court_poly = get_court_polygon(cv2.resize(first_frame, (target_w, target_h)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    trail = deque(maxlen=10)
    bounces = []
    final_call = "NO IMPACT"
    impact_idx = -1
    all_frames = []

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Resize immediately for performance
        frame_res = cv2.resize(frame, (target_w, target_h))
        
        # AI Detection
        results = model(frame_res, stream=True, classes=[32], conf=0.25, verbose=False)
        
        ball_pos = None
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                ball_pos = (int((x1+x2)/2), int((y1+y2)/2))
                trail.appendleft(ball_pos)
                break

        # Safety Check: Only run physics if ball is found
        if ball_pos is not None and len(trail) > 5:
            t = list(trail)
            # Detect bounce (peak in Y trajectory)
            if t[1][1] > t[0][1] + 2 and t[1][1] > t[2][1] + 2:
                if ball_pos[1] > target_h * 0.4:
                    res = cv2.pointPolygonTest(court_poly, (float(t[1][0]), float(t[1][1])), False)
                    final_call = "IN" if res >= -10.0 else "OUT"
                    bounces.append((t[1][0], t[1][1], final_call))
                    impact_idx = idx

        # Draw Tracking Trail
        for i in range(1, len(trail)):
            thickness = max(1, int(5 - i/2)) # Fixed: thickness must be > 0
            cv2.line(frame_res, trail[i-1], trail[i], (0, 255, 136), thickness, cv2.LINE_AA)
        
        # Draw Verdict Markers
        for bx, by, call in bounces:
            color = (0, 255, 0) if call == "IN" else (0, 0, 255)
            cv2.circle(frame_res, (bx, by), 10, color, -1)
            cv2.putText(frame_res, f"VERDICT: {call}", (bx+15, by-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        all_frames.append(frame_res)
        idx += 1

    # SLOW-MOTION RENDERING (0.5x at impact)
    # Slow down 10 frames before and 5 frames after bounce
    slow_mo_start = max(0, impact_idx - 10) if impact_idx != -1 else -1
    
    for i in range(len(all_frames)):
        out.write(all_frames[i])
        # Duplicate frames during impact window
        if impact_idx != -1 and slow_mo_start < i <= impact_idx + 5:
            out.write(all_frames[i]) 

    cap.release()
    out.release()
    return {"status": final_call}

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('video')
        if file:
            ts = int(time.time())
            in_path = os.path.join(app.config['UPLOAD_FOLDER'], f"raw_{ts}.mp4")
            out_path = os.path.join(app.config['UPLOAD_FOLDER'], f"drs_{ts}.mp4")
            file.save(in_path)
            stats = process_video_picklevision(in_path, out_path)
            return render_template('index.html', processed=True, 
                                   video_url=url_for('static', filename='uploads/'+os.path.basename(out_path)), 
                                   stats=stats)
    return render_template('index.html', processed=False)

if __name__ == '__main__':
    app.run(debug=True)  