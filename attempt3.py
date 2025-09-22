#!/usr/bin/env python3
"""
scouting_detection_and_planning.py

Prototype module:
 - Extracts frames from a video.
 - Runs YOLOv8 person detection on frames (ultralytics).
 - Produces human counts, clusters (DBSCAN), top-3 priority clusters.
 - Maps each cluster to a cardinal direction (N/E/S/W).
 - Builds a simple occupancy grid from obstacle bounding boxes.
 - Plans a shortest (A*) grid path from a start point to a cluster centroid.
 - Visualizes final output (detections + clusters + path).
"""

import os
import cv2
import math
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import DBSCAN
from collections import namedtuple
import heapq

# -------------------------
# Config / defaults
# -------------------------
MODEL_WEIGHTS = "yolov8n.pt"
FRAME_RATE_EXTRACT = 1
CONF_THRESH = 0.25
DBSCAN_EPS_PIX = 60
DBSCAN_MIN_SAMPLES = 2
GRID_CELL_SIZE = 20
SAFETY_MARGIN_PIX = 20
KIT_WEIGHT_PER_PERSON = 0.5
DRONE_FLEET = [
    {"id": "D1", "payload_kg": 6.0, "max_range_km": 10},
    {"id": "D2", "payload_kg": 3.0, "max_range_km": 6},
    {"id": "D3", "payload_kg": 1.5, "max_range_km": 4},
    {"id": "D4", "payload_kg": 2.0, "max_range_km": 5},
]

# -------------------------
# Utilities
# -------------------------
def video_to_frames(video_path, out_dir="frames", fps_extract=FRAME_RATE_EXTRACT):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_every_n = max(1, int(round(video_fps / fps_extract)))
    idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_every_n == 0:
            fname = os.path.join(out_dir, f"frame_{saved:06d}.jpg")
            cv2.imwrite(fname, frame)
            saved += 1
        idx += 1
    cap.release()
    print(f"[video_to_frames] saved {saved} frames to {out_dir}")
    return out_dir

# -------------------------
# YOLOv8 person detection
# -------------------------
class YoloPersonDetector:
    def __init__(self, weights=MODEL_WEIGHTS, device="cpu"):
        print("[YoloPersonDetector] loading model...")
        self.model = YOLO(weights)
        self.device = device

    def detect_people(self, image, conf_thresh=CONF_THRESH):
        results = self.model(image, imgsz=1024, conf=conf_thresh, device=self.device, verbose=False)
        if len(results) == 0:
            return []
        r = results[0]
        boxes_out = []
        if hasattr(r, "boxes") and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, conf in zip(xyxy, cls, confs):
                if int(c) == 0:  # class 0 = person
                    cx = float((x1 + x2) / 2.0)
                    cy = float((y1 + y2) / 2.0)
                    boxes_out.append({"bbox": [int(x1), int(y1), int(x2), int(y2)],
                                      "centroid": (cx, cy),
                                      "conf": float(conf)})
        return boxes_out

# -------------------------
# Clustering & prioritization
# -------------------------
Cluster = namedtuple("Cluster", ["id", "count", "centroid", "members", "bbox"])

def cluster_people(detections, eps=DBSCAN_EPS_PIX, min_samples=DBSCAN_MIN_SAMPLES):
    if len(detections) == 0:
        return []
    pts = np.array([d["centroid"] for d in detections])
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(pts)
    labels = db.labels_
    clusters = {}
    for label, det in zip(labels, detections):
        key = f"noise_{id(det)}" if label == -1 else f"c{label}"
        clusters.setdefault(key, []).append(det)
    cluster_list = []
    for cid, members in clusters.items():
        count = len(members)
        cx = float(np.mean([m["centroid"][0] for m in members]))
        cy = float(np.mean([m["centroid"][1] for m in members]))
        x1 = min(m["bbox"][0] for m in members)
        y1 = min(m["bbox"][1] for m in members)
        x2 = max(m["bbox"][2] for m in members)
        y2 = max(m["bbox"][3] for m in members)
        cluster_list.append(Cluster(id=cid, count=count, centroid=(cx, cy),
                                    members=members, bbox=(x1, y1, x2, y2)))
    return cluster_list

def top_k_clusters(clusters, k=3):
    return sorted(clusters, key=lambda c: c.count, reverse=True)[:k]

# -------------------------
# Cardinal mapping
# -------------------------
def centroid_to_cardinal(centroid, image_shape):
    w, h = image_shape[1], image_shape[0]
    cx, cy = centroid
    dx = cx - w/2.0
    dy = h/2.0 - cy
    if abs(dx) > abs(dy):
        return "East" if dx > 0 else "West"
    else:
        return "North" if dy > 0 else "South"

# -------------------------
# Grid + A*
# -------------------------
def build_occupancy_grid(image_shape, obstacle_bboxes,
                         cell_size=GRID_CELL_SIZE, safety_margin=SAFETY_MARGIN_PIX):
    h, w = image_shape[0], image_shape[1]
    cols = int(math.ceil(w / cell_size))
    rows = int(math.ceil(h / cell_size))
    grid = np.zeros((rows, cols), dtype=np.uint8)
    for (x1,y1,x2,y2) in obstacle_bboxes:
        x1i = max(0, x1 - safety_margin)
        y1i = max(0, y1 - safety_margin)
        x2i = min(w-1, x2 + safety_margin)
        y2i = min(h-1, y2 + safety_margin)
        c1 = int(x1i // cell_size)
        r1 = int(y1i // cell_size)
        c2 = int(x2i // cell_size)
        r2 = int(y2i // cell_size)
        grid[r1:r2+1, c1:c2+1] = 1
    return grid, rows, cols

def pixel_to_cell(pt, cell_size=GRID_CELL_SIZE):
    x, y = pt
    return int(y // cell_size), int(x // cell_size)

def cell_to_pixel_center(cell, cell_size=GRID_CELL_SIZE):
    r, c = cell
    return c * cell_size + cell_size//2, r * cell_size + cell_size//2

def astar(grid, start_cell, goal_cell, allow_diagonal=False):
    rows, cols = grid.shape
    def heuristic(a,b): return math.hypot(b[0]-a[0], b[1]-a[1])
    neighbors4 = [(1,0),(-1,0),(0,1),(0,-1)]
    neighbors8 = neighbors4 + [(1,1),(1,-1),(-1,1),(-1,-1)]
    neighbors = neighbors8 if allow_diagonal else neighbors4
    open_set = []
    heapq.heappush(open_set, (heuristic(start_cell, goal_cell), 0, start_cell, None))
    came_from, gscore, closed = {}, {start_cell:0}, set()
    while open_set:
        f, g, current, parent = heapq.heappop(open_set)
        if current in closed: continue
        came_from[current] = parent
        if current == goal_cell:
            path, cur = [], current
            while cur: path.append(cur); cur = came_from[cur]
            return path[::-1]
        closed.add(current)
        r,c = current
        for dr,dc in neighbors:
            nr,nc = r+dr, c+dc
            if 0<=nr<rows and 0<=nc<cols and grid[nr,nc]==0:
                tentative_g = g + math.hypot(dr,dc)
                if (nr,nc) not in gscore or tentative_g<gscore[(nr,nc)]:
                    gscore[(nr,nc)] = tentative_g
                    heapq.heappush(open_set,(tentative_g+heuristic((nr,nc),goal_cell),tentative_g,(nr,nc),current))
    return None

def smooth_path_cells(path):
    if not path or len(path)<3: return path
    out=[path[0]]
    for i in range(1,len(path)-1):
        x0,y0 = path[i-1][1], path[i-1][0]
        x1,y1 = path[i][1], path[i][0]
        x2,y2 = path[i+1][1], path[i+1][0]
        if (x1-x0)*(y2-y1)==(y1-y0)*(x2-x1): continue
        out.append(path[i])
    out.append(path[-1]); return out

# -------------------------
# Assign drones
# -------------------------
def assign_drones_to_cluster(cluster, drones=DRONE_FLEET, kit_weight=KIT_WEIGHT_PER_PERSON):
    required = cluster.count*kit_weight
    drones_sorted = sorted(drones,key=lambda d:d['payload_kg'])
    for d in drones_sorted:
        if d['payload_kg']>=required:
            return [{"drone_id":d['id'],"payload_needed_kg":required,"num_kits":cluster.count,"note":"single"}]
    remaining,assignments=required,[]
    for d in sorted(drones,key=lambda x:-x['payload_kg']):
        if remaining<=0: break
        take=min(d['payload_kg'],remaining)
        assignments.append({"drone_id":d['id'],"payload_needed_kg":take,"num_kits":int(take/kit_weight),"note":"partial"})
        remaining-=take
    if remaining>0:
        assignments.append({"drone_id":None,"payload_needed_kg":remaining,"num_kits":int(math.ceil(remaining/kit_weight)),"note":"unsatisfied"})
    return assignments

# -------------------------
# Visualization
# -------------------------
def draw_clusters_on_image(img, clusters):
    out = img.copy()
    for c in clusters:
        x1,y1,x2,y2 = c.bbox
        cv2.rectangle(out,(x1,y1),(x2,y2),(0,255,0),2)
        cx,cy=int(c.centroid[0]),int(c.centroid[1])
        cv2.circle(out,(cx,cy),6,(0,0,255),-1)
        cv2.putText(out,f"{c.id} n={c.count}",(x1,max(10,y1-10)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
    return out

def draw_path_on_image(img,path_cells):
    out=img.copy()
    pts=[cell_to_pixel_center(c) for c in path_cells]
    for p in pts: cv2.circle(out,(int(p[0]),int(p[1])),3,(255,0,0),-1)
    for i in range(len(pts)-1):
        cv2.line(out,pts[i],pts[i+1],(255,0,0),2)
    return out

# -------------------------
# Pipeline
# -------------------------
def pipeline_on_frame(image, detector, drone_fleet=DRONE_FLEET):
    detections=detector.detect_people(image)
    clusters=cluster_people(detections)
    clusters_top=top_k_clusters(clusters,k=3)
    obstacle_bboxes=[c.bbox for c in clusters]
    grid,_,_=build_occupancy_grid(image.shape,obstacle_bboxes)
    start_px=(image.shape[1]//2,image.shape[0]-10)
    vis=image.copy()
    vis=draw_clusters_on_image(vis,clusters)
    if clusters_top:
        target_px=(int(clusters_top[0].centroid[0]),int(clusters_top[0].centroid[1]))
        path=astar(grid,pixel_to_cell(start_px),pixel_to_cell(target_px))
        if path:
            path=smooth_path_cells(path)
            vis=draw_path_on_image(vis,path)
    cv2.imwrite("pipeline_result.png",vis)
    print("[pipeline] visualization saved -> pipeline_result.png")
    return {"people_count":len(detections),
            "clusters":clusters_top,
            "assignments":{c.id:assign_drones_to_cluster(c,drone_fleet) for c in clusters_top}}

# -------------------------
# Main
# -------------------------
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--video",default=None)
    parser.add_argument("--image",default=None)
    args=parser.parse_args()
    det=YoloPersonDetector(weights=MODEL_WEIGHTS,device="cpu")
    if args.video:
        frames_dir=video_to_frames(args.video)
        sample_frame=os.path.join(frames_dir,sorted(os.listdir(frames_dir))[len(os.listdir(frames_dir))//2])
        img=cv2.imread(sample_frame)
    elif args.image:
        img=cv2.imread(args.image)
    else:
        raise SystemExit("Please pass --video or --image")
    result=pipeline_on_frame(img,det)
    print("Pipeline result summary:",result)
