"""
naval_video_tracker.py

Single-file app:
- Tkinter GUI to load video or webcam
- YOLOv8 detection toggle
- IOU-based tracker for object identities & counting
- Speed estimation (px -> m/s) using pixels_per_meter and fps
- SQLite logging of counts per video
- Optional saving of annotated output video

Dependencies:
pip install ultralytics opencv-python pillow numpy
"""

import os
import time
import math
import sqlite3
import threading
from collections import defaultdict, deque
from datetime import datetime
from glob import glob

import cv2
import numpy as np
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# ---------------- CONFIG ----------------
DEFAULT_MODEL_PATH = "/Users/khadar/Desktop/YOLOv8-DeepSORT-Object-Tracking/runs/detect/train/weights/best1.pt"
DB_PATH =  r"D:\naval\naval_counts.db"

DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT =720
IOU_THRESHOLD = 0.5
MAX_MISSES = 40  # how many frames a track can be missing before deletion
# ----------------------------------------


# ---------- Simple IOU tracker ----------
def iou(boxA, boxB):
    # boxes are [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter = interW * interH
    areaA = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    areaB = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


class Track:
    def __init__(self, tid, box, cls_id, frame_idx, centroid=None):
        self.id = tid
        self.box = box  # [x1,y1,x2,y2]
        self.cls = cls_id
        self.last_seen = frame_idx
        self.start_frame = frame_idx
        self.misses = 0
        self.trace = deque(maxlen=50)  # history of centroids
        if centroid is None:
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            centroid = (cx, cy)
        self.trace.append(centroid)
        self.speed_m_s = 0.0
        self.counted = False  # whether this track has been counted in DB


class IOUTracker:
    def __init__(self, iou_thresh=IOU_THRESHOLD, max_misses=MAX_MISSES):
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self.tracks = dict()  # tid -> Track
        self.next_id = 1

    def update(self, detections, frame_idx):
        """
        detections: list of (x1,y1,x2,y2, cls_id, conf)
        returns: list of tracks (updated)
        """
        assigned = set()
        det_boxes = [d[:4] for d in detections]
        det_cls = [d[4] for d in detections]

        track_ids = list(self.tracks.keys())

        # if no detections, mark all tracks as missed and maybe delete them
        if len(det_boxes) == 0:
            for tid in track_ids:
                self.tracks[tid].misses += 1
            # remove stale tracks
            to_delete = [tid for tid, tr in self.tracks.items() if tr.misses > self.max_misses]
            for tid in to_delete:
                del self.tracks[tid]
            return list(self.tracks.values())

        # if no existing tracks, create new ones for all detections
        if len(track_ids) == 0:
            for i, box in enumerate(det_boxes):
                t = Track(self.next_id, box, det_cls[i], frame_idx)
                self.tracks[self.next_id] = t
                self.next_id += 1
            return list(self.tracks.values())

        # build IoU matrix between existing tracks and detections
        iou_mat = np.zeros((len(track_ids), len(det_boxes)), dtype=float)
        for i, tid in enumerate(track_ids):
            for j, db in enumerate(det_boxes):
                iou_mat[i, j] = iou(self.tracks[tid].box, db)

        # greedy assignment: for each track, choose best detection > threshold
        matches = []
        for i, tid in enumerate(track_ids):
            if len(det_boxes) == 0:
                continue
            best_j = np.argmax(iou_mat[i])
            best_iou = iou_mat[i, best_j]
            if best_iou >= self.iou_thresh:
                if det_cls[best_j] == self.tracks[tid].cls:
                    matches.append((i, best_j, best_iou))
                elif best_iou > 0.6:
                    matches.append((i, best_j, best_iou))

        # unique detection assignment
        matches = sorted(matches, key=lambda x: x[2], reverse=True)
        used_dets, used_tracks = set(), set()

        for i, j, _ in matches:
            if j in used_dets or i in used_tracks:
                continue
            used_dets.add(j)
            used_tracks.add(i)
            tid = track_ids[i]
            box = det_boxes[j]
            clsid = det_cls[j]
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            tr = self.tracks[tid]
            tr.box = box
            tr.cls = clsid
            tr.last_seen = frame_idx
            tr.misses = 0
            tr.trace.append((cx, cy))
            assigned.add(j)

        # increment misses for unmatched tracks
        for i, tid in enumerate(track_ids):
            if i not in used_tracks:
                self.tracks[tid].misses += 1

        # create new tracks for unmatched detections
        for j, box in enumerate(det_boxes):
            if j in assigned:
                continue
            clsid = det_cls[j]
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            tr = Track(self.next_id, box, clsid, frame_idx, centroid=(cx, cy))
            self.tracks[self.next_id] = tr
            self.next_id += 1

        # delete stale tracks
        to_delete = [tid for tid, tr in self.tracks.items() if tr.misses > self.max_misses]
        for tid in to_delete:
            del self.tracks[tid]

        return list(self.tracks.values())


# ---------- Database helpers ----------
def init_db(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS video_counts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        video_name TEXT,
        timestamp TEXT,
        duration REAL,
        total_ship INTEGER,
        total_ship INTEGER,
        total_carrier INTEGER,
        total_coastguard INTEGER,
        total_container INTEGER,
        total_ship INTEGER,
        total_tug INTEGER
    )
    """)
    conn.commit()
    conn.close()


def insert_count_record(video_name, duration, counts, db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
    INSERT INTO video_counts (
        video_name, timestamp, duration,
        total_ship, total_ship, total_carrier,
        total_coastguard, total_container, total_ship, total_tug
    ) VALUES (?,?,?,?,?,?,?,?,?,?)
    """, (
        video_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), duration,
        counts.get('ship', 0),
        counts.get('ship', 0),
        counts.get('Carrier', 0),
        counts.get('CoastGuard', 0),
        counts.get('Container', 0),
        counts.get('ship', 0),
        counts.get('Tug', 0)
    ))
    conn.commit()
    conn.close()


# ---------- GUI + processing ----------
class NavalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Naval Tracker & Counter")
        self.root.geometry(f"{DISPLAY_WIDTH+40}x{DISPLAY_HEIGHT+200}")
        # model & state
        self.model = None
        self.model_path = DEFAULT_MODEL_PATH
        self.video_path = None
        self.cap = None
        self.running = False
        self.paused = False
        self.frame_idx = 0
        self.tracker = IOUTracker()
        self.counts = defaultdict(int)  # total counts for this video
        self.tracked_ids_counted = set()
        self.pixels_per_meter = 10.0  # user set
        self.target_fps = 30
        self.save_output = tk.BooleanVar(value=False)
        self.output_writer = None
        self.out_path = None
        self.setup_ui()
        self.auto_side = "both"  # "left", "right", or "both"
        self._frames_since_side_check = 0
        self._side_check_interval = 30  # recompute direction every 30 frames
        self._trace_count = 5           # use last 5 positions to decide direction
        self._margin = 0.15   
        self._side_check_interval = 10   # was 30 → checks more frequently
        self._trace_count = 5            # number of past points used for direction (keep 5)
        self._margin = 0.1               # smaller margin = more sensitive direction switch
          # 15% difference threshold to switch side

        init_db()

    def setup_ui(self):
        frm = tk.Frame(self.root)
        frm.pack(padx=10, pady=8, fill=tk.X)

        # model controls
        tk.Label(frm, text="Model path:").grid(row=0, column=0, sticky="w")
        self.model_entry = tk.Entry(frm, width=60)
        self.model_entry.grid(row=0, column=1, columnspan=3, sticky="w")
        self.model_entry.insert(0, self.model_path)
        tk.Button(frm, text="Load Model", command=self.load_model).grid(row=0, column=4, padx=4)

        # video controls
        tk.Button(frm, text="Load Video", command=self.load_video).grid(row=1, column=0, pady=6)
        tk.Button(frm, text="Start", command=self.start).grid(row=1, column=1)
        tk.Button(frm, text="Pause/Resume", command=self.toggle_pause).grid(row=1, column=2)
        tk.Button(frm, text="Stop", command=self.stop).grid(row=1, column=3)

        tk.Checkbutton(frm, text="Enable YOLO", command=self.toggle_model, onvalue=1, offvalue=0).grid(row=1, column=4)
        tk.Checkbutton(frm, text="Save annotated video", variable=self.save_output).grid(row=1, column=5)

        # parameters
        tk.Label(frm, text="FPS:").grid(row=2, column=0, sticky="e")
        self.fps_entry = tk.Entry(frm, width=6); self.fps_entry.grid(row=2, column=1, sticky="w"); self.fps_entry.insert(0, "30")
        tk.Label(frm, text="px per meter:").grid(row=2, column=2, sticky="e")
        self.ppm_entry = tk.Entry(frm, width=6); self.ppm_entry.grid(row=2, column=3, sticky="w"); self.ppm_entry.insert(0, "10")

        tk.Label(frm, text="Confidence:").grid(row=2, column=4, sticky="e")
        self.conf_entry = tk.Entry(frm, width=6); self.conf_entry.grid(row=2, column=5, sticky="w"); self.conf_entry.insert(0, "0.35")

        # display
        self.canvas = tk.Label(self.root)
        self.canvas.pack(padx=10, pady=6)

        # info label
        self.info_label = tk.Label(self.root, text="No video loaded", anchor="w")
        self.info_label.pack(fill=tk.X, padx=10)

    def load_model(self):
        path = self.model_entry.get().strip()
        if not path:
            messagebox.showerror("Error", "Provide a model path")
            return
        try:
            self.model = YOLO(path)
            self.model_path = path
            messagebox.showinfo("Model", f"Model loaded: {path}")
        except Exception as e:
            messagebox.showerror("Model load error", str(e))

    def load_video(self):
        p = filedialog.askopenfilename(title="Select video",
                                       filetypes=[("Video", "*.mp4;*.avi;*.mov;*.mkv"), ("All files","*.*")])
        if not p:
            return
        self.video_path = p
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
        self.cap = cv2.VideoCapture(self.video_path)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.fps_entry.delete(0, tk.END); self.fps_entry.insert(0, str(int(fps)))
        self.info_label.config(text=f"Loaded: {os.path.basename(self.video_path)}  FPS:{int(fps)}")
        # prepare output writer if saving
        # will be created on Start
        self.reset_state()
        self.tracker = IOUTracker()  # fresh tracker for each video


    def reset_state(self):
        self.tracker = IOUTracker()
        self.counts = defaultdict(int)
        self.tracked_ids_counted = set()
        self.frame_idx = 0
        self.last_time = None
        if self.output_writer:
            try:
                self.output_writer.release()
            except:
                pass
            self.output_writer = None

    def start(self):
        if self.cap is None:
            messagebox.showwarning("No video", "Load a video first.")
            return
        if self.model is None:
            messagebox.showwarning("No model", "Load a YOLO model first.")
            return
        if self.running:
            return
        # update params
        try:
            self.target_fps = max(1, int(float(self.fps_entry.get())))
        except:
            self.target_fps = 30
        try:
            self.pixels_per_meter = float(self.ppm_entry.get())
        except:
            self.pixels_per_meter = 10.0
        self.conf_thresh = float(self.conf_entry.get() or 0.4)
        # prepare writer if saving
        if self.save_output.get():
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_name = os.path.splitext(os.path.basename(self.video_path))[0]
            self.out_path = os.path.join(os.path.dirname(self.video_path), f"{out_name}_annotated.mp4")
            self.output_writer = cv2.VideoWriter(self.out_path, fourcc, self.target_fps, (w, h))
            print("Saving annotated video to:", self.out_path)

        self.running = True
        self.paused = False
        self.thread = threading.Thread(target=self.process_loop, daemon=True)
        self.thread.start()
        self.info_label.config(text="Processing started...")

    def toggle_pause(self):
        if not self.running:
            return
        self.paused = not self.paused
        self.info_label.config(text="Paused" if self.paused else "Processing...")

    def stop(self):
        """Stop processing manually and save final frame."""
        if not self.running:
            return

        print(" Stop pressed — stopping video thread...")
        self.running = False

        # Safely release the video capture
        if self.cap:
            try:
                self.cap.release()
            except Exception as e:
                print(f" Error releasing video: {e}")

        # Allow background thread to finish cleanly
        time.sleep(0.3)

        # Trigger final save (DB + last frame)
        try:
            self.finalize_and_save()
        except Exception as e:
            print(f" Finalize failed: {e}")

        # Update GUI
        self.info_label.config(text="Stopped manually by user.")


    def process_loop(self):
        start_time = time.time()
        while self.running and self.cap.isOpened():
            if self.paused:
                time.sleep(0.05)
                continue
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_idx += 1
            frame_time = time.time()
            detections = []

            # ------------- YOLO DETECTION -------------
            if self.model is not None:
                try:
                    res = self.model.predict(frame, imgsz=960, conf=self.conf_thresh + 0.05, iou=0.45, verbose=False)[0]

                    for box in res.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        if conf < self.conf_thresh:
                            continue
                        frame_w = frame.shape[1]
                        side_boundary = frame_w // 2
                        cx = (x1 + x2) / 2

                        # --- auto-direction filtering ---
                        if self.auto_side == "right" and cx < side_boundary:
                            continue
                        elif self.auto_side == "left" and cx > side_boundary:
                            continue
                        # if self.auto_side == "both" → accept all

                        detections.append((x1, y1, x2, y2, cls_id, conf))

                except Exception as e:
                    print("Detection error:", e)

            # ------------- TRACKING UPDATE -------------
            tracks = self.tracker.update(detections, self.frame_idx)
        # ------------- AUTO DIRECTION ANALYSIS (inserted around line 65) -------------
 # Increment the frame counter
            self._frames_since_side_check += 1

            if self._frames_since_side_check >= self._side_check_interval:
                right_votes = 0
                left_votes = 0
                valid_tracks = 0

                for tr in tracks:
                    pts = tr.trace

                    # If trace too short, skip but keep tracking count
                    if len(pts) < 2:
                        continue

                    # Compare last few positions for motion direction
                    step = min(self._trace_count, len(pts) - 1)
                    x_old = pts[-step][0]
                    x_new = pts[-1][0]
                    dx = x_new - x_old

                    if abs(dx) < 2:  # ignore tiny movement
                        continue

                    valid_tracks += 1
                    if dx > 0:
                        right_votes += 1
                    else:
                        left_votes += 1

                # Decision logic (robust)
                if valid_tracks == 0:
                    chosen = "both"
                else:
                    frac_right = right_votes / valid_tracks
                    frac_left = left_votes / valid_tracks
                    if frac_right - frac_left > 0.15:
                        chosen = "right"
                    elif frac_left - frac_right > 0.15:
                        chosen = "left"
                    else:
                        chosen = "both"

                self.auto_side = chosen
                self._frames_since_side_check = 0


            # ------------- SPEED + COUNTING -------------
            alias_map = {
                "ship": "ship",
                "ship": "ship",
                "ship": "ship",
                "carrier": "Carrier",
                "coastguard": "CoastGuard",
                "container": "Container",
                "ship": "ship",
                "tug": "Tug"
            }

            for tr in tracks:
                # speed calculation
                if len(tr.trace) >= 2:
                    x0, y0 = tr.trace[-2]
                    x1, y1 = tr.trace[-1]
                    pixel_dist = math.hypot(x1 - x0, y1 - y0)
                    dt = 1.0 / max(1, self.target_fps)
                    meters = pixel_dist / max(1e-6, self.pixels_per_meter)
                    tr.speed_m_s = meters / dt

                # counting logic
                    if (not tr.counted) and (tr.id not in self.tracked_ids_counted):
                        # Normalize the detected class label
                        normalized_label = "ship"

                        # Only count if object moved sufficiently
                        if len(tr.trace) >= 5:
                            x0, y0 = tr.trace[0]
                            x1, y1 = tr.trace[-1]
                            dist = math.hypot(x1 - x0, y1 - y0)
                            if dist > 50:  # adjust distance as needed
                                self.counts[normalized_label] += 1
                                tr.counted = True
                                self.tracked_ids_counted.add(tr.id)
                                print(f"Counted: {normalized_label} → Total = {self.counts[normalized_label]}")

            # ------------- DRAW VISUALS -------------
            vis = frame.copy()

            # ---------- DRAW TRACKS ----------
            allowed_classes = ["ship", "ship", "ship", "ship"]  # include ship synonym

            for tr in tracks:
                x1, y1, x2, y2 = map(int, tr.box)

                if self.model is not None and tr.cls in self.model.names:
                    clsname = self.model.names[tr.cls].strip().lower()
                else:
                    clsname = f"unknown({tr.cls})"

                # Draw every detection but filter overlay text
                color = (0, 200, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis, f"Ship ID{tr.id}", (x1, max(y1 - 6, 10)),
            cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2)

                cv2.putText(vis, f"{tr.speed_m_s:.2f} m/s", (x1, y2 + 25),
                            cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 0), 2)


                # Trace
                pts = [(int(px), int(py)) for (px, py) in tr.trace]
                for i in range(1, len(pts)):
                    cv2.line(vis, pts[i - 1], pts[i], (0, 255, 255), 2)

            # ---------- OVERLAY COUNTS ----------
            y0 = 30
            y0 += 35

            txt = f"Ship: {self.counts.get('ship', 0)}"
            cv2.putText(vis, txt, (10, y0 + 25),
            cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)


            # ---------- DISPLAY FRAME ----------
            disp = cv2.resize(vis, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(disp)
            imgtk = ImageTk.PhotoImage(image=im)

            def update_canvas(imgtk=imgtk):
                self.canvas.imgtk = imgtk
                self.canvas.configure(image=imgtk)

            self.root.after_idle(update_canvas)


            def update_canvas(imgtk=imgtk):
                self.canvas.imgtk = imgtk
                self.canvas.configure(image=imgtk)

            self.root.after_idle(update_canvas)

            # ------------- SAVE OUTPUT -------------
            if self.output_writer is not None:
                try:
                    self.output_writer.write(vis)
                except Exception as e:
                    print("Video write error:", e)

            # ------------- FRAME RATE CONTROL -------------
            elapsed = time.time() - frame_time
            time.sleep(max(0.0, (1.0 / self.target_fps) - elapsed))

        # ------------- FINALIZATION -------------
 # ------------- FINALIZATION (Safe Stop & Save) -------------
        try:
            self.running = False
            if self.cap:
                self.cap.release()

            total_dur = time.time() - start_time
            self.info_label.config(
                text=f"Processing stopped. Duration: {total_dur:.1f}s. Counts: {dict(self.counts)}"
            )

            video_name = os.path.basename(self.video_path) if self.video_path else "camera"

            # --- Ensure we have a valid frame to save ---
            if 'vis' not in locals() or vis is None:
                print("⚠️ No last frame captured, skipping save.")
                return

            # --- Ensure directory exists ---
            frames_dir = os.path.join(os.path.dirname(__file__), "naval_web", "static", "frames")
            os.makedirs(frames_dir, exist_ok=True)

            # --- Save last frame safely ---
            last_frame_path = os.path.join(frames_dir, f"{os.path.splitext(video_name)[0]}_lastframe.jpg")
            try:
                cv2.imwrite(last_frame_path, vis)
                print(f"✅ Saved last detection frame at: {last_frame_path}")
            except Exception as e:
                print(f"⚠️ Failed to save last frame: {e}")

            # --- Insert into DB or dashboard ---
            try:
                from db_utils import insert_video_summary
                insert_video_summary(video_name, self.counts, last_frame_path)
                print(f" Counts saved to DB for {video_name}: {dict(self.counts)}")
            except Exception as e:
                print(f"⚠️ DB insert failed: {e}")

            # --- Release writer if active ---
            if self.output_writer:
                try:
                    self.output_writer.release()
                except:
                    pass
                self.output_writer = None

        except Exception as e:
            print(f"⚠️ Finalization error: {e}")


    def toggle_model(self):
        # simple toggle: unload model (not freeing GPU memory) or set to None
        if self.model is None:
            # try reload
            try:
                self.model = YOLO(self.model_entry.get().strip())
                messagebox.showinfo("Model", "Model loaded")
            except Exception as e:
                messagebox.showerror("Model error", str(e))
        else:
            # turn off by setting model to None (detections skipped)
            self.model = None
            messagebox.showinfo("Model", "Model disabled (toggle to load again)")

    def finalize_and_save(self):
        """Save the latest counts to the database when video stops."""
        try:
            if not self.video_path or not self.counts:
                print(" No video or counts found, skipping DB save.")
                return

            video_name = os.path.basename(self.video_path)
            total_dur = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if self.cap else 0
            insert_count_record(video_name, total_dur, self.counts, db_path=DB_PATH)
            print(f" Counts saved to DB for {video_name}: {dict(self.counts)}")
        except Exception as e:
            print(" DB save failed:", e)




def main():
    root = tk.Tk()
    app = NavalApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (setattr(app, 'running', False), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    main()
