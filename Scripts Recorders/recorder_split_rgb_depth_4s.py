"""
Femto Bolt / Orbbec SPLIT Recorder (4s) – Subject Only (No Session)
--------------------------------------------------------------------

- 4 second clips
- Preview window
- Press 'c' to record
- Press 'q' to quit
- Prompts ONLY for Subject
- No session level
- Saves RGB + Depth independently with timestamps

Folder structure:
DataSamplesRaw/<Subject>/<ClipYYYYmmdd_HHMMSS>/
    color/
    depth/
    color_meta.csv
    depth_meta.csv
"""

import time
import csv
import queue
import threading
from pathlib import Path

import pyorbbecsdk as ob
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBAlignMode

import cv2
import numpy as np


class AsyncByteWriter:
    def __init__(self, maxsize=50000):
        self.q = queue.Queue(maxsize=maxsize)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def submit(self, path: Path, data: bytes):
        self.q.put((str(path), data))

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            path, data = item
            try:
                with open(path, "wb") as f:
                    f.write(data)
            except Exception as e:
                print(f"[Writer] {e} writing {path}")
            finally:
                self.q.task_done()

    def close(self):
        try:
            self.q.put_nowait(None)
        except Exception:
            pass
        self.t.join(timeout=3.0)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def try_profile(plist, w, h, fmt, fps):
    try:
        return plist.get_video_stream_profile(w, h, fmt, fps)
    except Exception:
        return None


def pick_color_profile(pipeline: Pipeline):
    c_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    for w, h, fmt, fps in [
        (1280, 720, ob.OBFormat.MJPG, 30),
        (1280, 720, ob.OBFormat.MJPG, 25),
        (640,  480, ob.OBFormat.MJPG, 30),
        (640,  480, ob.OBFormat.MJPG, 25),
    ]:
        p = try_profile(c_list, w, h, fmt, fps)
        if p:
            return p
    return c_list.get_default_video_stream_profile()


def pick_depth_profile(pipeline: Pipeline):
    d_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    for fps in (25, 30, 20, 15, 12, 10, 6):
        p = try_profile(d_list, 512, 512, ob.OBFormat.Y16, fps)
        if p:
            return p
    return d_list.get_default_video_stream_profile()


def decode_mjpg_bytes(jpeg_bytes: bytes):
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main():
    duration = 4.0
    root = Path("DataSamplesRaw")

    # 🔹 Ask for Subject only
    subject = input("Enter Subject ID: ").strip()
    if not subject:
        print("Subject cannot be empty.")
        return

    pipeline = Pipeline()
    config = Config()

    color_prof = pick_color_profile(pipeline)
    depth_prof = pick_depth_profile(pipeline)

    config.enable_stream(color_prof)
    config.enable_stream(depth_prof)
    config.set_align_mode(OBAlignMode.DISABLE)

    print("\nSelected profiles:")
    print("  COLOR:", f"{color_prof.get_width()}x{color_prof.get_height()} fps={color_prof.get_fps()}")
    print("  DEPTH:", f"{depth_prof.get_width()}x{depth_prof.get_height()} fps={depth_prof.get_fps()}")
    print("\nPress 'c' to record 4s clip | 'q' quit\n")

    pipeline.start(config)
    writer = AsyncByteWriter()

    recording = False
    rec_start = 0.0
    last_preview = np.zeros((480, 640, 3), dtype=np.uint8)

    try:
        while True:
            frames = pipeline.wait_for_frames(200)
            now = time.time()

            color_frame = frames.get_color_frame() if frames else None
            depth_frame = frames.get_depth_frame() if frames else None

            if color_frame is not None:
                try:
                    img = decode_mjpg_bytes(color_frame.get_data())
                    if img is not None:
                        last_preview = img
                except Exception:
                    pass

            disp = last_preview.copy()

            if recording:
                elapsed = now - rec_start
                cv2.putText(disp, f"REC {elapsed:.1f}/{duration:.1f}s",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(disp, "Press 'c' to record 4s clip | 'q' quit",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow("Recorder 4s", disp)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            if (not recording) and key == ord('c'):
                recording = True
                rec_start = time.time()

                clip_name = time.strftime("Clip%Y%m%d_%H%M%S")
                clip_dir = root / subject / clip_name
                color_dir = clip_dir / "color"
                depth_dir = clip_dir / "depth"
                ensure_dir(color_dir)
                ensure_dir(depth_dir)

                color_meta = open(clip_dir / "color_meta.csv", "w", newline="", encoding="utf-8")
                depth_meta = open(clip_dir / "depth_meta.csv", "w", newline="", encoding="utf-8")
                cw = csv.writer(color_meta)
                dw = csv.writer(depth_meta)
                cw.writerow(["frame", "timestamp", "width", "height", "format"])
                dw.writerow(["frame", "timestamp", "width", "height", "format"])

                c_idx = d_idx = 0

                print(f"Recording 4s clip to {clip_dir}")

                while time.time() - rec_start < duration:
                    frames = pipeline.wait_for_frames(200)
                    tnow = time.time()

                    c = frames.get_color_frame() if frames else None
                    d = frames.get_depth_frame() if frames else None

                    if c is not None:
                        fname = f"frame_{c_idx:06d}"
                        writer.submit(color_dir / f"{fname}.jpg", c.get_data())
                        cw.writerow([c_idx, f"{tnow:.6f}", c.get_width(), c.get_height(), int(c.get_format())])
                        c_idx += 1

                    if d is not None:
                        fname = f"frame_{d_idx:06d}"
                        writer.submit(depth_dir / f"{fname}.raw", d.get_data())
                        dw.writerow([d_idx, f"{tnow:.6f}", d.get_width(), d.get_height(), int(d.get_format())])
                        d_idx += 1

                color_meta.close()
                depth_meta.close()

                print(f"Saved clip with {c_idx} RGB and {d_idx} Depth frames.\n")
                recording = False

    finally:
        try:
            pipeline.stop()
        except Exception:
            pass
        writer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
