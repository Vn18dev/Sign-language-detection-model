"""
Step 3 - the application.

Run:  python app.py
      python app.py --force-unlock     (developer override, ignores the clock)

Two recognition modes in one window:
  * Live video  - webcam stream with landmarks, the predicted word, a
                  confidence bar and a sentence that builds up from
                  stable predictions.
  * Upload image - pick a photo, get the word plus the top-3 scores.

Both modes are gated: outside the operating window set in config.py
(default 6:00 PM - 10:00 PM) the camera is shut down, the buttons are
disabled and a lock panel counts down to the next unlock.
"""

import argparse
import queue
import sys
import threading
from datetime import datetime
from collections import Counter, deque

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

import config
import hand_utils
from hand_utils import (HandDetector, LandmarkSmoother, landmarks_to_features,
                        bounding_box, generate_synthetic_sign_image)


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------
class SignModel:
    def __init__(self, path=config.MODEL_PATH, simulate=False):
        self.simulated = False
        if not path.exists():
            if not simulate:
                raise FileNotFoundError(
                    f"No trained model at {path}.\n"
                    "Run  python collect_data.py  then  python train_model.py\n"
                    "(or pass --simulate for simulation mode)"
                )
            self.pipeline = None
            self.labels = list(config.LABELS)
            self.algorithm = "SimCentroidFallback"
            self.test_accuracy = None
            self.simulated = True
            return

        try:
            import joblib
        except ModuleNotFoundError as exc:
            if exc.name in {"joblib", "sklearn"}:
                raise RuntimeError(
                    f"The model dependencies are missing from {sys.executable}.\n"
                    "From the project folder, install them with:\n"
                    "  python -m pip install -r requirements.txt\n"
                    "Then run the app with that same Python interpreter."
                ) from exc
            raise

        try:
            bundle = joblib.load(path)
        except ModuleNotFoundError as exc:
            if exc.name == "sklearn" or (exc.name and exc.name.startswith("sklearn.")):
                raise RuntimeError(
                    f"This saved model requires scikit-learn, but it is missing from "
                    f"{sys.executable}.\n"
                    "From the project folder, run:\n"
                    "  python -m pip install -r requirements.txt\n"
                    "Then run the app with that same Python interpreter."
                ) from exc
            raise
        self.pipeline = bundle["pipeline"]
        self.labels = list(bundle["labels"])
        self.algorithm = bundle.get("algorithm", "model")
        self.test_accuracy = bundle.get("test_accuracy")

    def predict(self, features: np.ndarray):
        """Return (label, confidence, [(label, prob), ...] sorted desc)."""
        if self.simulated or self.pipeline is None:
            # Deterministic lightweight simulation scoring from feature norm
            scores = np.array([
                1.0 / (1.0 + abs(float(np.mean(features)) * 10.0 - i))
                for i in range(len(self.labels))
            ], dtype=np.float64)
            probs = scores / np.sum(scores)
        else:
            x = features.reshape(1, -1)
            if hasattr(self.pipeline, "predict_proba"):
                probs = self.pipeline.predict_proba(x)[0]
            else:  # pragma: no cover
                pred = self.pipeline.predict(x)[0]
                probs = np.array([1.0 if l == pred else 0.0 for l in self.labels])
        order = np.argsort(probs)[::-1]
        ranked = [(self.labels[i], float(probs[i])) for i in order]
        return ranked[0][0], ranked[0][1], ranked


# ---------------------------------------------------------------------------
# Camera worker - capture + inference off the UI thread
# ---------------------------------------------------------------------------
class CameraWorker(threading.Thread):
    def __init__(self, model, out_queue):
        super().__init__(daemon=True)
        self.model = model
        self.q = out_queue
        self._stop_event = threading.Event()
        self.detector = None
        self.error = None

    def stop(self):
        self._stop_event.set()

    def run(self):
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        if not cap.isOpened():
            self.error = "Could not open the camera (is another app using it?)."
            cap.release()
            try:
                self.q.put_nowait(("error", self.error))
            except queue.Full:
                pass
            return

        try:
            self.detector = HandDetector(
                static_image_mode=False, max_hands=config.CAMERA_MAX_HANDS,
                require_mediapipe=True,
            )
            smoother = LandmarkSmoother()
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                label, conf = None, 0.0
                raw_landmarks, handedness_list = self.detector.find(frame)
                landmarks_list = smoother.smooth(raw_landmarks, handedness_list)

                if landmarks_list is not None:
                    HandDetector.draw(frame, landmarks_list)

                    for hand_idx, landmarks in enumerate(landmarks_list):
                        x1, y1, x2, y2 = bounding_box(
                            landmarks, w, h
                        )

                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (255, 163, 77),
                            2
                        )
                        side = (handedness_list[hand_idx]
                                if handedness_list and hand_idx < len(handedness_list)
                                else f"Hand {hand_idx + 1}")
                        cv2.putText(frame, side, (x1, max(84, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 163, 77), 2)

                    feats = landmarks_to_features(
                        landmarks_list,
                        handedness_list
                    )

                    label, conf, _ = self.model.predict(feats)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.q.full():
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        pass
                self.q.put(("frame", (rgb, label, conf)))
        except Exception as exc:
            if not self._stop_event.is_set():
                try:
                    self.q.put_nowait(("error", f"Camera or hand tracker failed: {exc}"))
                except queue.Full:
                    pass
        finally:
            cap.release()
            if self.detector:
                self.detector.close()


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class SignApp(tk.Tk):
    def __init__(self, model, force_unlock=False):
        super().__init__()
        self.model = model
        self.force_unlock = force_unlock

        self.title("Sign Language Recognition System")
        self.configure(bg=config.BG)
        self.geometry("1180x760")
        self.minsize(1040, 700)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.worker = None
        self.frame_q = queue.Queue(maxsize=2)
        self.history = deque(maxlen=config.SMOOTHING_WINDOW)
        self.stable_count = 0
        self.last_committed = None
        self.live_photo = None
        self.upload_photo = None
        self.unlocked = None  # forces a first state refresh
        self._fps_t0 = datetime.now()
        self._fps_n = 0
        self._tick_job = None
        self._drain_job = None

        self._build_styles()
        self._build_header()
        self._build_body()
        self._build_statusbar()

        self._tick()                 # 1 Hz clock + gate check
        self._drain_frames()         # ~30 Hz UI refresh

    # -- styling -----------------------------------------------------------
    def _build_styles(self):
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure("TNotebook", background=config.BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=config.PANEL, foreground=config.MUTED,
                    padding=(18, 10), font=("Segoe UI", 10, "bold"), borderwidth=0)
        s.map("TNotebook.Tab",
              background=[("selected", config.BG)],
              foreground=[("selected", config.ACCENT)])
        s.configure("Conf.Horizontal.TProgressbar", troughcolor="#252b36",
                    background=config.ACCENT, borderwidth=0, thickness=16)

    def _label(self, parent, text, size=10, bold=False, fg=None, bg=None):
        return tk.Label(parent, text=text, bg=bg or config.PANEL,
                        fg=fg or config.TEXT,
                        font=("Segoe UI", size, "bold" if bold else "normal"))

    def _button(self, parent, text, cmd, colour=None):
        return tk.Button(parent, text=text, command=cmd,
                         bg=colour or config.ACCENT, fg="#0b0e13",
                         activebackground=colour or config.ACCENT,
                         relief="flat", bd=0, padx=16, pady=8,
                         cursor="hand2", font=("Segoe UI", 10, "bold"),
                         disabledforeground="#59606d")

    # -- header ------------------------------------------------------------
    def _build_header(self):
        bar = tk.Frame(self, bg=config.PANEL, height=74)
        bar.pack(fill="x", side="top")
        bar.pack_propagate(False)

        left = tk.Frame(bar, bg=config.PANEL)
        left.pack(side="left", padx=18, pady=10)
        self._label(left, "Sign Language Recognition", 16, True).pack(anchor="w")
        sub = f"{self.model.algorithm} on 21 hand landmarks"
        if self.model.test_accuracy is not None:
            sub += f"  |  test accuracy {self.model.test_accuracy:.1%}"
        self._label(left, sub, 9, fg=config.MUTED).pack(anchor="w")

        right = tk.Frame(bar, bg=config.PANEL)
        right.pack(side="right", padx=18)
        self.clock_lbl = self._label(right, "", 15, True)
        self.clock_lbl.pack(anchor="e")
        self.window_lbl = self._label(
            right, f"Operating window  {hand_utils.window_label()}", 9, fg=config.MUTED)
        self.window_lbl.pack(anchor="e")

        self.badge = tk.Label(bar, text="  CHECKING  ", bg=config.WARN, fg="#0b0e13",
                              font=("Segoe UI", 10, "bold"), padx=10, pady=4)
        self.badge.pack(side="right", padx=6)

    # -- body --------------------------------------------------------------
    def _build_body(self):
        self.body = tk.Frame(self, bg=config.BG)
        self.body.pack(fill="both", expand=True, padx=14, pady=12)

        self.nb = ttk.Notebook(self.body)
        self.nb.pack(fill="both", expand=True)
        self.live_tab = tk.Frame(self.nb, bg=config.BG)
        self.upload_tab = tk.Frame(self.nb, bg=config.BG)
        self.nb.add(self.live_tab, text="  Live video  ")
        self.nb.add(self.upload_tab, text="  Upload image  ")

        self._build_live_tab()
        self._build_upload_tab()

        # Lock overlay - packed over the body when outside the window.
        self.lock_frame = tk.Frame(self.body, bg=config.BG)
        inner = tk.Frame(self.lock_frame, bg=config.PANEL)
        inner.place(relx=0.5, rely=0.5, anchor="center")
        self._label(inner, "🔒", 40).pack(pady=(26, 6))
        self._label(inner, "Recognition is locked", 18, True).pack(padx=70)
        self.lock_msg = self._label(
            inner, "", 11, fg=config.MUTED)
        self.lock_msg.pack(pady=(8, 4))
        self.lock_count = self._label(inner, "", 22, True, fg=config.ACCENT)
        self.lock_count.pack(pady=(4, 28))

    def _build_live_tab(self):
        wrap = tk.Frame(self.live_tab, bg=config.BG)
        wrap.pack(fill="both", expand=True)

        left = tk.Frame(wrap, bg=config.PANEL)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=8)
        video_frame = tk.Frame(left, bg="#0b0e13", width=800, height=450)
        video_frame.pack(fill="both", expand=True, padx=10, pady=10)
        video_frame.pack_propagate(False)

        self.video_canvas = tk.Label(
            video_frame,
            bg="#0b0e13",
            text="Camera is off\n\nPress  Start camera",
            fg=config.MUTED,
            font=("Segoe UI", 12)
        )
        self.video_canvas.pack(fill="both", expand=True)

        ctrl = tk.Frame(left, bg=config.PANEL)
        ctrl.pack(fill="x", padx=10, pady=(0, 12))
        self.start_btn = self._button(ctrl, "Start camera", self.start_camera, config.OK)
        self.start_btn.pack(side="left")
        self.stop_btn = self._button(ctrl, "Stop camera", self.stop_camera, config.DANGER)
        self.stop_btn.pack(side="left", padx=8)
        self.stop_btn.config(state="disabled")
        self.fps_lbl = self._label(ctrl, "", 9, fg=config.MUTED)
        self.fps_lbl.pack(side="right")

        right = tk.Frame(wrap, bg=config.PANEL, width=330)
        right.pack(side="right", fill="y", pady=8)
        right.pack_propagate(False)

        self._label(right, "PREDICTION", 9, True, fg=config.MUTED).pack(anchor="w", padx=16, pady=(18, 2))
        self.live_word = self._label(right, "—", 30, True, fg=config.ACCENT)
        self.live_word.pack(anchor="w", padx=16)
        self.live_conf_bar = ttk.Progressbar(right, style="Conf.Horizontal.TProgressbar",
                                             maximum=100, length=290)
        self.live_conf_bar.pack(padx=16, pady=(10, 4))
        self.live_conf_lbl = self._label(right, "confidence 0%", 9, fg=config.MUTED)
        self.live_conf_lbl.pack(anchor="w", padx=16)

        tk.Frame(right, bg="#2a3140", height=1).pack(fill="x", padx=16, pady=16)

        self._label(right, "SENTENCE", 9, True, fg=config.MUTED).pack(anchor="w", padx=16)
        self.sentence_box = tk.Text(right, height=7, wrap="word", bg="#0f131a",
                                    fg=config.TEXT, relief="flat", bd=0,
                                    font=("Segoe UI", 12), padx=10, pady=10)
        self.sentence_box.pack(fill="x", padx=16, pady=8)
        row = tk.Frame(right, bg=config.PANEL)
        row.pack(fill="x", padx=16)
        self._button(row, "Space", self.add_space, "#2f3746").pack(side="left")
        self._button(row, "Clear", self.clear_sentence, "#2f3746").pack(side="left", padx=6)

        self._label(
            right,
            f"A word is added once it is held steady\nfor {config.STABLE_FRAMES_TO_COMMIT} frames above "
            f"{int(config.CONFIDENCE_THRESHOLD * 100)}% confidence.",
            8, fg=config.MUTED,
        ).pack(anchor="w", padx=16, pady=14)

    def _build_upload_tab(self):
        wrap = tk.Frame(self.upload_tab, bg=config.BG)
        wrap.pack(fill="both", expand=True)

        left = tk.Frame(wrap, bg=config.PANEL)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=8)
        self.upload_canvas = tk.Label(
            left, bg="#0b0e13", fg=config.MUTED, font=("Segoe UI", 12),
            text="No image loaded\n\nChoose a photo of a single hand sign")
        self.upload_canvas.pack(fill="both", expand=True, padx=10, pady=10)

        ctrl = tk.Frame(left, bg=config.PANEL)
        ctrl.pack(fill="x", padx=10, pady=(0, 12))
        self.browse_btn = self._button(ctrl, "Choose image…", self.choose_image)
        self.browse_btn.pack(side="left")
        self.sim_btn = self._button(ctrl, "Simulate sign", self.simulate_upload, "#2f3746")
        self.sim_btn.pack(side="left", padx=(8, 0))
        self.path_lbl = self._label(ctrl, "", 9, fg=config.MUTED)
        self.path_lbl.pack(side="left", padx=12)

        right = tk.Frame(wrap, bg=config.PANEL, width=330)
        right.pack(side="right", fill="y", pady=8)
        right.pack_propagate(False)

        self._label(right, "PREDICTION", 9, True, fg=config.MUTED).pack(anchor="w", padx=16, pady=(18, 2))
        self.up_word = self._label(right, "—", 30, True, fg=config.ACCENT)
        self.up_word.pack(anchor="w", padx=16)
        self.up_conf_lbl = self._label(right, "", 9, fg=config.MUTED)
        self.up_conf_lbl.pack(anchor="w", padx=16, pady=(6, 0))

        tk.Frame(right, bg="#2a3140", height=1).pack(fill="x", padx=16, pady=16)
        self._label(right, "TOP 3 SCORES", 9, True, fg=config.MUTED).pack(anchor="w", padx=16)

        self.top_rows = []
        for _ in range(3):
            row = tk.Frame(right, bg=config.PANEL)
            row.pack(fill="x", padx=16, pady=5)
            name = self._label(row, "—", 10, True)
            name.pack(anchor="w")
            bar = ttk.Progressbar(row, style="Conf.Horizontal.TProgressbar",
                                  maximum=100, length=290)
            bar.pack(anchor="w", pady=2)
            self.top_rows.append((name, bar))

    def _build_statusbar(self):
        bar = tk.Frame(self, bg=config.PANEL, height=30)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        self.status = self._label(bar, "Ready.", 9, fg=config.MUTED)
        self.status.pack(side="left", padx=14)
        words = " · ".join(self.model.labels)
        self._label(bar, f"Vocabulary: {words}", 9, fg=config.MUTED).pack(side="right", padx=14)

    # -- access gate -------------------------------------------------------
    def _tick(self):
        now = datetime.now()
        self.clock_lbl.config(text=now.strftime("%I:%M:%S %p").lstrip("0"))

        active = self.force_unlock or hand_utils.is_active(now)
        remaining = hand_utils.fmt_delta(hand_utils.time_until_change(now))

        if active != self.unlocked:
            self.unlocked = active
            self._apply_gate(active)

        if active:
            txt = "  ACTIVE  " if not self.force_unlock else "  DEV UNLOCK  "
            self.badge.config(text=txt, bg=config.OK if not self.force_unlock else config.WARN)
            if not self.force_unlock:
                self.status.config(text=f"Inside the operating window. Locks again in {remaining}.")
        else:
            self.badge.config(text="  LOCKED  ", bg=config.DANGER)
            self.lock_count.config(text=remaining)
            self.status.config(text=f"Outside the operating window. Unlocks in {remaining}.")

        self._tick_job = self.after(1000, self._tick)

    def _apply_gate(self, active: bool):
        if active:
            self.lock_frame.pack_forget()
            self.nb.pack(fill="both", expand=True)
            for b in (self.start_btn, self.browse_btn, self.sim_btn):
                b.config(state="normal")
        else:
            self.stop_camera()
            self.nb.pack_forget()
            self.lock_frame.pack(fill="both", expand=True)
            self.lock_msg.config(
                text=f"This system only runs between {hand_utils.window_label()}.\n"
                     f"It will unlock automatically.")
            for b in (self.start_btn, self.browse_btn, self.sim_btn, self.stop_btn):
                b.config(state="disabled")

    def _guard(self) -> bool:
        if self.force_unlock or hand_utils.is_active():
            return True
        messagebox.showwarning(
            "Locked",
            f"Recognition is only available between {hand_utils.window_label()}.")
        return False

    # -- live mode ---------------------------------------------------------
    def start_camera(self):
        if not self._guard() or (self.worker and self.worker.is_alive()):
            return
        self.history.clear()
        self.stable_count = 0
        self.last_committed = None
        self.worker = CameraWorker(self.model, self.frame_q)
        self.worker.start()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status.config(text="Camera running.")
        self._fps_t0 = datetime.now()
        self._fps_n = 0

    def stop_camera(self):
        if self.worker and self.worker.is_alive():
            self.worker.stop()
            self.worker.join(timeout=2.0)
        self.worker = None
        while not self.frame_q.empty():
            try:
                self.frame_q.get_nowait()
            except queue.Empty:
                break
        self.live_photo = None
        self.video_canvas.config(image="", text="Camera is off\n\nPress  Start camera")
        self.live_word.config(text="—")
        self.live_conf_bar["value"] = 0
        self.live_conf_lbl.config(text="confidence 0%")
        self.fps_lbl.config(text="")
        if self.unlocked:
            self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def _drain_frames(self):
        try:
            kind, payload = self.frame_q.get_nowait()
        except queue.Empty:
            kind = None
        if kind == "error":
            self.stop_camera()
            messagebox.showerror("Camera error", payload)
        elif kind == "frame":
            self._render_live(*payload)
        self._drain_job = self.after(15, self._drain_frames)

    def _render_live(self, rgb, label, conf):
        img = Image.fromarray(rgb)

        w = self.video_canvas.winfo_width()
        h = self.video_canvas.winfo_height()

        if w > 1 and h > 1:
            img_ratio = img.width / img.height
            canvas_ratio = w / h

            if img_ratio > canvas_ratio:
                new_w = w
                new_h = int(w / img_ratio)
            else:
                new_h = h
                new_w = int(h * img_ratio)

            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.live_photo = ImageTk.PhotoImage(img)
        self.video_canvas.config(image=self.live_photo, text="")

        self._fps_n += 1
        elapsed = (datetime.now() - self._fps_t0).total_seconds()
        if elapsed >= 1.0:
            self.fps_lbl.config(text=f"{self._fps_n / elapsed:4.1f} fps")
            self._fps_t0, self._fps_n = datetime.now(), 0

        if label is None:
            self.history.append(None)
            self.live_word.config(text="no hand", fg=config.MUTED)
            self.live_conf_bar["value"] = 0
            self.live_conf_lbl.config(text="confidence 0%")
            self.stable_count = 0
            return

        self.history.append(label if conf >= config.CONFIDENCE_THRESHOLD else None)
        votes = [v for v in self.history if v]
        smoothed = Counter(votes).most_common(1)[0][0] if votes else None

        if smoothed and conf >= config.CONFIDENCE_THRESHOLD:
            self.live_word.config(text=smoothed.replace("_", " "), fg=config.ACCENT)
        else:
            self.live_word.config(text=label.replace("_", " ") + " ?", fg=config.WARN)
        self.live_conf_bar["value"] = conf * 100
        self.live_conf_lbl.config(text=f"confidence {conf:.0%}")

        # Commit a word to the sentence once it has been held steady.
        if smoothed and conf >= config.CONFIDENCE_THRESHOLD:
            self.stable_count += 1
            if (self.stable_count >= config.STABLE_FRAMES_TO_COMMIT
                    and smoothed != self.last_committed):
                self.sentence_box.insert("end", smoothed.replace("_", " ") + " ")
                self.sentence_box.see("end")
                self.last_committed = smoothed
                self.stable_count = 0
        else:
            self.stable_count = 0
            self.last_committed = None

    def add_space(self):
        self.sentence_box.insert("end", "\n")
        self.last_committed = None

    def clear_sentence(self):
        self.sentence_box.delete("1.0", "end")
        self.last_committed = None

    # -- upload mode -------------------------------------------------------
    def choose_image(self):
        if not self._guard():
            return
        path = filedialog.askopenfilename(
            title="Choose an image of a hand sign",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        self.predict_image(path)

    def simulate_upload(self):
        if not self._guard():
            return
        frame = generate_synthetic_sign_image("HELLO")
        self._predict_frame(frame, source_label="synthetic_sign_demo.png")

    def predict_image(self, path):
        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Unreadable file", "That file could not be opened as an image.")
            return
        self._predict_frame(frame, source_label=path)

    def _predict_frame(self, frame, source_label=""):
        detector = HandDetector(static_image_mode=True, max_hands=config.CAMERA_MAX_HANDS)
        try:
            landmarks_list, handedness_list = detector.find(frame)
        finally:
            detector.close()

        h, w = frame.shape[:2]

        if landmarks_list is None:
            self.up_word.config(text="no hand", fg=config.WARN)
            self.up_conf_lbl.config(text="No hand was detected in this image.")
            for name, bar in self.top_rows:
                name.config(text="—")
                bar["value"] = 0
            self._show_upload(frame)
            self.status.config(text="No hand detected - try a clearer, better-lit photo.")
            return

        HandDetector.draw(frame, landmarks_list)

        for landmarks in landmarks_list:
            x1, y1, x2, y2 = bounding_box(landmarks, w, h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 163, 77), 2)

        feats = landmarks_to_features(landmarks_list, handedness_list)
        label, conf, ranked = self.model.predict(feats)

        colour = config.ACCENT if conf >= config.CONFIDENCE_THRESHOLD else config.WARN
        self.up_word.config(text=label.replace("_", " "), fg=colour)
        note = "" if conf >= config.CONFIDENCE_THRESHOLD else "  (low confidence)"
        hand_txt = ", ".join(handedness_list) if handedness_list else "Unknown"
        self.up_conf_lbl.config(text=f"confidence {conf:.1%}{note}   |   {hand_txt} hand")

        for (name, bar), (lbl, p) in zip(self.top_rows, ranked[:3]):
            name.config(text=f"{lbl.replace('_', ' ')}   {p:.1%}")
            bar["value"] = p * 100

        self._show_upload(frame)
        short = source_label if len(source_label) < 48 else "…" + source_label[-45:]
        self.path_lbl.config(text=short)
        self.status.config(text=f"Predicted {label} at {conf:.1%} confidence.")

    def _show_upload(self, bgr):
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        w = max(self.upload_canvas.winfo_width(), 360)
        h = max(self.upload_canvas.winfo_height(), 280)
        img.thumbnail((w, h))
        self.upload_photo = ImageTk.PhotoImage(img)
        self.upload_canvas.config(image=self.upload_photo, text="")

    # -- shutdown ----------------------------------------------------------
    def on_close(self):
        if self._tick_job is not None:
            self.after_cancel(self._tick_job)
        if self._drain_job is not None:
            self.after_cancel(self._drain_job)
        self.stop_camera()
        self.destroy()


def run_headless_simulation(force_unlock=False):
    """Runs an end-to-end headless simulation verifying time-gate, detection, and prediction."""
    now = datetime.now()
    active = force_unlock or hand_utils.is_active(now)
    print(f"Operating window : {hand_utils.window_label()}")
    print(f"Current time     : {now.strftime('%I:%M:%S %p').lstrip('0')}")
    print(f"Gate status      : {'ACTIVE' if active else 'LOCKED'} (until change: {hand_utils.fmt_delta(hand_utils.time_until_change(now))})")

    model = SignModel(simulate=True)
    frame = generate_synthetic_sign_image("HELLO")
    detector = HandDetector(static_image_mode=True, max_hands=2)
    try:
        landmarks_list, handedness_list = detector.find(frame)
    finally:
        detector.close()

    if landmarks_list is None:
        print("Simulation result: no hand detected")
        return

    feats = landmarks_to_features(landmarks_list, handedness_list)
    label, conf, ranked = model.predict(feats)
    print(f"Model            : {model.algorithm} (simulated={model.simulated})")
    print(f"Detected hands   : {len(landmarks_list)} ({', '.join(handedness_list or [])})")
    print(f"Top prediction   : {label} ({conf:.1%})")
    print("Top 3            :", ", ".join(f"{l}={p:.1%}" for l, p in ranked[:3]))


def main():
    ap = argparse.ArgumentParser(description="Sign language recognition GUI")
    ap.add_argument("--force-unlock", action="store_true",
                    help="developer override: ignore the operating window")
    ap.add_argument("--simulate", action="store_true",
                    help="run an end-to-end headless simulation without camera or trained model")
    args = ap.parse_args()

    if args.simulate:
        run_headless_simulation(force_unlock=args.force_unlock)
        return

    try:
        model = SignModel()
    except (FileNotFoundError, RuntimeError) as exc:
        root = tk.Tk()
        root.withdraw()
        title = "Model missing" if isinstance(exc, FileNotFoundError) else "Dependencies missing"
        messagebox.showerror(title, str(exc))
        return

    SignApp(model, force_unlock=args.force_unlock).mainloop()


if __name__ == "__main__":
    main()
