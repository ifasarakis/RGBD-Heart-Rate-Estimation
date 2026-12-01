"""
Femto Bolt / Orbbec SPLIT Recorder (4s) – Subject Only + hr.txt per clip
------------------------------------------------------------------------
- Prompts for Subject at startup
- Preview window
- Press 'c' to record a 4s clip
- Press 'q' to quit
- Before each clip, prompts for HR in bpm (or Enter to fill later).
  Always writes DataSamplesRaw/<Subject>/<Clip...>/hr.txt

Folders:
DataSamplesRaw/<Subject>/<ClipYYYYmmdd_HHMMSS>/
  color/ frame_XXXXXX.jpg
  depth/ frame_XXXXXX.raw
  color_meta.csv
  depth_meta.csv
  hr.txt
"""

import time, csv, queue, threading
from pathlib import Path

import pyorbbecsdk as ob
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBAlignMode

import cv2
import numpy as np

DURATION_SEC = 4.0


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


def prompt_hr() -> str:
    s = input("Enter HR for this clip (bpm) or press Enter to fill later: ").strip()
    if not s:
        return "UNKNOWN"
    try:
        float(s)
        return s
    except Exception:
        print("Invalid number. Writing UNKNOWN. Edit hr.txt later.")
        return "UNKNOWN"


def main():
    root = Path("DataSamplesRaw")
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
    config.set_align_mode(OBAlignMode.SW_MODE)

    print("\nPress 'c' to record 4s clip | 'q' quit\n")

    pipeline.start(config)
    writer = AsyncByteWriter()

    last_preview = np.zeros((480, 640, 3), dtype=np.uint8)

    try:
        while True:
            frames = pipeline.wait_for_frames(200)
            color_frame = frames.get_color_frame() if frames else None
            if color_frame is not None:
                try:
                    img = decode_mjpg_bytes(color_frame.get_data())
                    if img is not None:
                        last_preview = img
                except Exception:
                    pass

            disp = last_preview.copy()
            cv2.putText(disp, "Press 'c' to record 4s clip | 'q' quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Recorder 4s (hr.txt)", disp)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            if key == ord('c'):
                hr_text = prompt_hr()

                clip_name = time.strftime("Clip%Y%m%d_%H%M%S")
                clip_dir = root / subject / clip_name
                color_dir = clip_dir / "color"
                depth_dir = clip_dir / "depth"
                ensure_dir(color_dir)
                ensure_dir(depth_dir)

                (clip_dir / "hr.txt").write_text(hr_text, encoding="utf-8")

                color_meta = open(clip_dir / "color_meta.csv", "w", newline="", encoding="utf-8")
                depth_meta = open(clip_dir / "depth_meta.csv", "w", newline="", encoding="utf-8")
                cw = csv.writer(color_meta); dw = csv.writer(depth_meta)
                cw.writerow(["frame", "timestamp", "width", "height", "format"])
                dw.writerow(["frame", "timestamp", "width", "height", "format"])

                c_idx = d_idx = 0
                rec_start = time.time()
                print(f"Recording to {clip_dir} (HR={hr_text})")

                while time.time() - rec_start < DURATION_SEC:
                    frames2 = pipeline.wait_for_frames(200)
                    tnow = time.time()
                    c = frames2.get_color_frame() if frames2 else None
                    d = frames2.get_depth_frame() if frames2 else None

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

                color_meta.close(); depth_meta.close()
                print(f"Saved: RGB={c_idx}, Depth={d_idx}. hr.txt={hr_text}\n")

    finally:
        try: pipeline.stop()
        except Exception: pass
        try: writer.close()
        except Exception: pass
        try: cv2.destroyAllWindows()
        except Exception: pass


if __name__ == "__main__":
    main()
