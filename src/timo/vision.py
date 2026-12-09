from collections import deque
import math
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from timo.config import IMAGE_MODEL_PATH, LANDMARKER_PATH, TABULAR_MODEL_PATH

cv2 = mp = mp_python = mp_vision = YOLO = xgb = torch = None


class ML:
    ready = False
    error = None
    closing = False
    lock = threading.Lock()
    image_model = None
    tabular_model = None
    landmarker = None
    focused_idx = 1
    t0 = time.monotonic()
    last_ts_ms = -1

    @classmethod
    def close(cls):
        with cls.lock:
            cls.closing = True
            lm = cls.landmarker
            cls.landmarker = None
        if lm is not None:
            try:
                lm.close()
            except Exception:
                pass


def _import_ml_libraries():
    global cv2, mp, mp_python, mp_vision, YOLO, xgb, torch
    import cv2 as _cv2
    import mediapipe as _mp
    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision
    import torch as _torch
    from ultralytics import YOLO as _YOLO
    import xgboost as _xgb

    _torch.set_num_threads(1)
    try:
        _cv2.setNumThreads(1)
    except Exception:
        pass
    cv2, mp, mp_python, mp_vision, YOLO, xgb, torch = (
        _cv2, _mp, _mp_python, _mp_vision, _YOLO, _xgb, _torch,
    )


class ModelLoader(QObject):
    loaded = Signal(bool)

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        t = time.monotonic()
        landmarker = None
        try:
            _import_ml_libraries()
            image_model = YOLO(IMAGE_MODEL_PATH)
            model = xgb.XGBClassifier(n_jobs=1)
            model.load_model(TABULAR_MODEL_PATH)
            model.set_params(n_jobs=1)
            model.get_booster().set_param({"nthread": 1})

            base_options = mp_python.BaseOptions(model_asset_path=str(LANDMARKER_PATH))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_facial_transformation_matrixes=True,
                num_faces=1,
                running_mode=mp_vision.RunningMode.VIDEO,
            )
            landmarker = mp_vision.FaceLandmarker.create_from_options(options)

            warmup = image_model(np.zeros((480, 640, 3), np.uint8), verbose=False)
            torch.set_num_threads(1)
            names = warmup[0].names
            focused_idx = next((k for k, v in names.items() if str(v).lower() == "focused"), 1)
            model.get_booster().inplace_predict(np.array([[0.0, 0.0]], dtype=np.float32))

            with ML.lock:
                if ML.closing:
                    try:
                        landmarker.close()
                    except Exception:
                        pass
                    return
                ML.image_model = image_model
                ML.tabular_model = model
                ML.landmarker = landmarker
                ML.focused_idx = focused_idx
                ML.t0 = time.monotonic()
                ML.last_ts_ms = -1
                ML.ready = True
            print(f"Timo: focus models ready in {time.monotonic() - t:.1f}s")
        except Exception as exc:
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
            ML.error = str(exc)
            print(f"Timo: could not load the focus models: {exc}")
        if not ML.closing:
            self.loaded.emit(ML.ready)


def open_camera():
    candidates = []
    if sys.platform == "win32":
        candidates.extend([(0, cv2.CAP_DSHOW), (0, None), (1, cv2.CAP_DSHOW), (1, None)])
    else:
        candidates.extend([(0, None), (1, None)])

    for idx, backend in candidates:
        cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        cap.release()
    return cv2.VideoCapture()


class VisionWorker(QThread):
    state_changed = Signal(str)
    camera_error = Signal(str)
    calibration_changed = Signal(bool)

    CALIBRATION_SECONDS = 2.5
    CALIBRATION_MIN_FRAMES = 15
    CALIBRATION_INTERVAL = 0.10
    TRACK_INTERVAL = 0.20
    YOLO_INTERVAL = 0.50
    EMA_TAU = 0.6
    WINDOW_SECONDS = 10.0
    AWAY_SECONDS = 5.0
    NO_FACE_RESET_SECONDS = 2.0
    STATE_DEBOUNCE = 3.0
    AWAY_RETURN_DEBOUNCE = 1.5
    READ_FAIL_TIMEOUT = 5.0

    def __init__(self):
        super().__init__()
        self.running = False
        self.reset_state()

    def reset_state(self, keep_calibration=False):
        now = time.monotonic()
        keep = (
            keep_calibration
            and getattr(self, "is_calibrated", False)
            and now - getattr(self, "calibrated_at", 0.0) < 1800
        )
        self.last_face_time = now
        self.last_sample_time = now
        self.last_yolo_time = 0.0
        self.last_p_image = 0.5
        if not keep:
            self.calibration_frames = []
            self.calibration_start = now
            self.baseline_pitch = 0.0
            self.baseline_yaw = 0.0
            self.is_calibrated = False
        self.p_smoothed = 0.5
        self.score_history = deque()
        self.current_state = "FOCUSED"
        self.pending_state = None
        self.state_change_timer = now

    @staticmethod
    def get_euler_angles(R):
        sy = math.hypot(R[0, 0], R[1, 0])
        if sy > 1e-6:
            pitch = math.atan2(R[2, 1], R[2, 2])
            yaw = math.atan2(-R[2, 0], sy)
        else:
            pitch = math.atan2(-R[1, 2], R[1, 1])
            yaw = math.atan2(-R[2, 0], sy)
        return math.degrees(pitch), math.degrees(yaw)

    def _classify_window(self, window_avg):
        if window_avg >= 0.6:
            return "FOCUSED"
        if window_avg <= 0.4:
            return "DISTRACTED"
        if self.current_state in ("FOCUSED", "DISTRACTED"):
            return self.current_state
        return "FOCUSED" if window_avg >= 0.5 else "DISTRACTED"

    def _update_state(self, target_state, now):
        if target_state == self.current_state:
            self.pending_state = None
            return
        if target_state == "AWAY":
            self.current_state = "AWAY"
            self.pending_state = None
            self.state_changed.emit("AWAY")
            return
        debounce = self.AWAY_RETURN_DEBOUNCE if self.current_state == "AWAY" else self.STATE_DEBOUNCE
        if target_state != self.pending_state:
            self.pending_state = target_state
            self.state_change_timer = now
        elif now - self.state_change_timer >= debounce:
            self.current_state = target_state
            self.pending_state = None
            self.state_changed.emit(self.current_state)

    def start_camera(self):
        if self.isRunning():
            return
        self.running = True
        self.start()

    def stop_camera(self):
        self.running = False
        if self.isRunning():
            self.wait(4000)

    stop = stop_camera

    def run(self):
        while self.running and not ML.ready and ML.error is None and not ML.closing:
            self.msleep(100)
        if not self.running or ML.closing:
            return
        if not ML.ready:
            print("Timo: focus models are not available, so the camera stays off.")
            self.camera_error.emit("Focus models unavailable — timer only.")
            return

        cap = open_camera()
        if not cap.isOpened():
            print("Timo: could not open the camera.")
            cap.release()
            self.camera_error.emit("Camera unavailable — timer only.")
            return

        self.reset_state(keep_calibration=True)
        if not self.is_calibrated:
            self.calibration_changed.emit(True)

        read_fail_since = None
        try:
            while self.running and not ML.closing:
                loop_start = time.monotonic()
                ret, frame = cap.read()
                if not ret or frame is None:
                    if read_fail_since is None:
                        read_fail_since = loop_start
                    elif loop_start - read_fail_since >= self.READ_FAIL_TIMEOUT:
                        print("Timo: camera feed stopped responding.")
                        self.camera_error.emit("Camera disconnected — timer only.")
                        return
                    self.msleep(50)
                    continue
                read_fail_since = None

                frame = cv2.flip(frame, 1)
                now = time.monotonic()

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                with ML.lock:
                    if ML.closing or ML.landmarker is None:
                        return
                    t_ms = max(ML.last_ts_ms + 1, int((now - ML.t0) * 1000))
                    ML.last_ts_ms = t_ms
                    result = ML.landmarker.detect_for_video(mp_img, t_ms)

                if result.face_landmarks and result.facial_transformation_matrixes:
                    self._handle_face(frame, result.facial_transformation_matrixes[0], now)
                else:
                    self._handle_no_face(now)

                interval = self.CALIBRATION_INTERVAL if not self.is_calibrated else self.TRACK_INTERVAL
                remaining_ms = int((interval - (time.monotonic() - loop_start)) * 1000)
                if remaining_ms > 5:
                    self.msleep(remaining_ms)
        finally:
            cap.release()

    def _handle_face(self, frame, matrix, now):
        self.last_face_time = now
        M = np.asarray(matrix)
        pitch, yaw = self.get_euler_angles(M[:3, :3])

        if not self.is_calibrated:
            self.calibration_frames.append((pitch, yaw))
            if (
                len(self.calibration_frames) >= self.CALIBRATION_MIN_FRAMES
                and now - self.calibration_start >= self.CALIBRATION_SECONDS
            ):
                self.baseline_pitch = float(np.median([f[0] for f in self.calibration_frames]))
                self.baseline_yaw = float(np.median([f[1] for f in self.calibration_frames]))
                self.is_calibrated = True
                self.calibrated_at = now
                self.last_sample_time = now
                self.calibration_changed.emit(False)
            return

        if now - self.last_yolo_time >= self.YOLO_INTERVAL:
            results_img = ML.image_model(frame, verbose=False)
            probs = results_img[0].probs.data.cpu().numpy()
            self.last_p_image = float(probs[ML.focused_idx])
            self.last_yolo_time = now

        pitch_cal = pitch - self.baseline_pitch
        yaw_cal = yaw - self.baseline_yaw
        p_tabular = float(
            ML.tabular_model.get_booster().inplace_predict(
                np.array([[pitch_cal, yaw_cal]], dtype=np.float32)
            )[0]
        )

        p_fused = 0.2 * self.last_p_image + 0.8 * p_tabular
        dt = max(0.01, min(now - self.last_sample_time, 2.0))
        self.last_sample_time = now
        alpha = 1.0 - math.exp(-dt / self.EMA_TAU)
        self.p_smoothed = (alpha * p_fused) + ((1.0 - alpha) * self.p_smoothed)

        self.score_history.append((now, self.p_smoothed))
        while self.score_history and now - self.score_history[0][0] > self.WINDOW_SECONDS:
            self.score_history.popleft()

        window_avg = sum(s for _, s in self.score_history) / len(self.score_history)
        target_state = self._classify_window(window_avg)
        self._update_state(target_state, now)

    def _handle_no_face(self, now):
        time_away = now - self.last_face_time
        if time_away > self.NO_FACE_RESET_SECONDS:
            self.score_history.clear()
            self.p_smoothed = 0.5
        if self.is_calibrated and time_away > self.AWAY_SECONDS:
            self._update_state("AWAY", now)
