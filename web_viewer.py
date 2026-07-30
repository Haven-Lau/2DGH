import socket
import json
import struct
import numpy as np
import cv2
import math
import threading
import time
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

cam_radius = 4.0
cam_pitch = math.pi / 4
cam_yaw = math.pi / 4
cam_center = np.array([0.0, 0.0, 0.0])
current_jpeg = None
current_metrics = {}

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
<title>2DGS Web Viewer</title>
<style>
body { margin: 0; overflow: hidden; background: #111; }
img { width: 100vw; height: 100vh; object-fit: contain; }
#status { position: absolute; top: 10px; left: 10px; color: #fff; font-family: monospace; background: rgba(0,0,0,0.5); padding: 10px; border-radius: 5px; }
</style>
</head>
<body>
<div id="status">Connecting...</div>
<img id="stream" src="/feed" onload="document.getElementById('status').innerText='Connected\n'+currentMetrics" onerror="document.getElementById('status').innerText='Disconnected'" />
<script>
let isDragging = false;
let lastX = 0;
let lastY = 0;
let accumDx = 0;
let accumDy = 0;
let accumZoom = 0;
let pendingUpdate = false;
let currentMetrics = "";

document.body.onmousedown = (e) => {
    isDragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
};
document.body.onmouseup = () => { isDragging = false; };
document.body.onmousemove = (e) => {
    if (!isDragging) return;
    accumDx += e.clientX - lastX;
    accumDy += e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    
    if (!pendingUpdate) {
        pendingUpdate = true;
        requestAnimationFrame(() => {
            let adx = accumDx, ady = accumDy, azoom = accumZoom;
            accumDx = 0; accumDy = 0; accumZoom = 0;
            fetch(`/update?dx=${adx}&dy=${ady}&zoom=${azoom}`).then(r => r.json()).then(data => {
                pendingUpdate = false;
                if(data.metrics) {
                    currentMetrics = `Points: ${data.metrics['#']}\nLoss: ${data.metrics.loss.toFixed(4)}\nPSNR: ${data.metrics.psnr ? data.metrics.psnr.toFixed(2) : 'N/A'}`;
                    document.getElementById('status').innerText = 'Connected\n' + currentMetrics;
                }
            });
        });
    }
};
document.body.onwheel = (e) => {
    accumZoom += e.deltaY;
    if (!pendingUpdate) {
        document.body.onmousemove({clientX: lastX, clientY: lastY}); // trigger update
    }
};
</script>
</body>
</html>
"""

def look_at(eye, center, up):
    f = center - eye
    f = f / np.linalg.norm(f)
    u = up / np.linalg.norm(up)
    s = np.cross(f, u)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m

def perspective(fovy, aspect, z_near, z_far):
    tan_half_fovy = math.tan(fovy / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = 1.0 / (aspect * tan_half_fovy)
    m[1, 1] = 1.0 / (tan_half_fovy)
    m[2, 2] = -(z_far + z_near) / (z_far - z_near)
    m[2, 3] = -(2.0 * z_far * z_near) / (z_far - z_near)
    m[3, 2] = -1.0
    return m

def _read_exact(s, count):
    buf = b''
    while len(buf) < count:
        packet = s.recv(count - len(buf))
        if not packet: return None
        buf += packet
    return buf

def gs_client_thread():
    global current_jpeg, cam_radius, cam_pitch, cam_yaw, cam_center, current_metrics
    
    with open("viewer_metrics.csv", "w", newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["time", "points", "loss", "psnr"])
        
        while True:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect(('127.0.0.1', 6009))
                print("Connected to 3DGS trainer.")
                
                l_bytes = _read_exact(s, 4)
                if not l_bytes: raise Exception("Closed")
                l = struct.unpack('I', l_bytes)[0]
                _read_exact(s, l)

                while True:
                    eye = cam_center + np.array([
                    cam_radius * math.cos(cam_pitch) * math.cos(cam_yaw),
                    cam_radius * math.cos(cam_pitch) * math.sin(cam_yaw),
                    cam_radius * math.sin(cam_pitch)
                ])
                    view_matrix = look_at(eye, cam_center, np.array([0.0, 0.0, 1.0]))
                    proj_matrix = perspective(0.8, 1.0, 0.01, 100.0)
                    view_proj = proj_matrix @ view_matrix
                    
                    req = {
                        "resolution_x": 800,
                        "resolution_y": 800,
                        "train": True,
                        "fov_y": 0.8,
                        "fov_x": 0.8,
                        "z_near": 0.01,
                        "z_far": 100.0,
                        "keep_alive": True,
                        "scaling_modifier": 1.0,
                        "view_matrix": view_matrix.T.flatten().tolist(), 
                        "view_projection_matrix": view_proj.T.flatten().tolist(),
                        "render_mode": 0
                    }
                    
                    req_bytes = json.dumps(req).encode('utf-8')
                    s.sendall(struct.pack('I', len(req_bytes)))
                    s.sendall(req_bytes)
                    
                    img_len = 800 * 800 * 3
                    img_bytes = _read_exact(s, img_len)
                    if not img_bytes: raise Exception("Closed")
                    
                    verify_len = struct.unpack('I', _read_exact(s, 4))[0]
                    _read_exact(s, verify_len)
                    
                    metrics_len = struct.unpack('I', _read_exact(s, 4))[0]
                    metrics_data = _read_exact(s, metrics_len).decode('utf-8')
                    current_metrics = json.loads(metrics_data)
                    
                    csv_writer.writerow([
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                        current_metrics.get('#', 0),
                        current_metrics.get('loss', 0),
                        current_metrics.get('psnr', 0)
                    ])
                    f.flush()
                    
                    img = np.frombuffer(img_bytes, dtype=np.uint8).reshape(800, 800, 3)
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    _, jpeg = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    current_jpeg = jpeg.tobytes()
                    
                    time.sleep(0.03)
                
            except Exception as e:
                print("Trainer not ready, retrying...", e)
                time.sleep(1)

class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass # mute logs

    def do_GET(self):
        global cam_radius, cam_pitch, cam_yaw
        parsed_path = urlparse(self.path)
        
        if parsed_path.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))
            
        elif parsed_path.path == '/update':
            qs = parse_qs(parsed_path.query)
            if 'dx' in qs and 'dy' in qs:
                cam_yaw += float(qs['dx'][0]) * 0.005
                cam_pitch += float(qs['dy'][0]) * 0.005
                cam_pitch = max(-math.pi/2 + 0.01, min(math.pi/2 - 0.01, cam_pitch))
            if 'zoom' in qs:
                cam_radius += float(qs['zoom'][0]) * 0.005
                cam_radius = max(0.1, cam_radius)
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"metrics": current_metrics}).encode('utf-8'))
            
        elif parsed_path.path == '/feed':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            
            while True:
                if current_jpeg is not None:
                    try:
                        self.wfile.write(b'--frame\r\n')
                        self.send_header('Content-type', 'image/jpeg')
                        self.end_headers()
                        self.wfile.write(current_jpeg)
                        self.wfile.write(b'\r\n')
                    except:
                        break
                time.sleep(0.03)

if __name__ == "__main__":
    t = threading.Thread(target=gs_client_thread, daemon=True)
    t.start()
    server = ThreadingHTTPServer(('0.0.0.0', 5000), ViewerHandler)
    print("Starting viewer on http://localhost:5000")
    server.serve_forever()
