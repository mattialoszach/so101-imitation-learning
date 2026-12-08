"""Desktop workflow for supervised SO-101 policy trials."""

import argparse
import signal
import tkinter as tk
from collections import Counter
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .backends import (
    JOINTS,
    VIEWS,
    Checkpoint,
    Connection,
    checkpoints_for_model,
    discover_checkpoints,
)
from .control import POLICY_PERIOD, Session
from .cycle import CycleSettings
from .recording import CameraRecording
from .timeline import ACCENT, BG, MUTED, PANEL, PAUSE, PLOT, TEXT, Timeline

CUTOFF_REMINDER = (
    "Returns are joint-space moves, not collision avoidance. Keep the physical cutoff in reach."
)
MODELS = {"diffusion": "Diffusion", "act": "ACT", "demo": "Demo"}


def theme(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=TEXT, font=("TkDefaultFont", 10))
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("Panel.TLabel", background=PANEL)
    style.configure("Heading.TLabel", background=PANEL, font=("TkDefaultFont", 11, "bold"))
    style.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
    style.configure("TCheckbutton", background=PANEL)
    style.map("TCheckbutton", background=[("active", PANEL)], foreground=[("active", TEXT)])
    style.configure("TButton", padding=(8, 5), background="#273852", bordercolor="#344760")
    style.map(
        "TButton",
        background=[("active", "#355174"), ("disabled", "#212a38")],
        foreground=[("disabled", "#7e8ca0")],
    )
    style.configure("Play.TButton", background="#23644f", font=("TkDefaultFont", 10, "bold"))
    style.map("Play.TButton", background=[("active", "#2d7f63"), ("disabled", "#212a38")])
    style.configure("Pause.TButton", background="#764e29", font=("TkDefaultFont", 10, "bold"))
    style.map("Pause.TButton", background=[("active", "#96663b"), ("disabled", "#212a38")])
    style.configure("TEntry", fieldbackground=PLOT, insertcolor=TEXT)
    style.configure(
        "TCombobox",
        fieldbackground=PLOT,
        selectbackground=PLOT,
        selectforeground=TEXT,
        insertcolor=TEXT,
        arrowcolor=TEXT,
        background="#293a53",
    )
    style.map("TCombobox", fieldbackground=[("readonly", PLOT)], foreground=[("readonly", TEXT)])
    root.option_add("*TCombobox*Listbox.background", PANEL)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", "#355174")


def panel(parent, title):
    frame = ttk.Frame(parent, style="Panel.TFrame", padding=(10, 8))
    frame.pack(fill="x", pady=(0, 7))
    ttk.Label(frame, text=title, style="Heading.TLabel").pack(anchor="w", pady=(0, 5))
    return frame


class Studio:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.export_results = SimpleQueue()
        self.last_frames = None
        self.last_display = None
        self.closing = self.exporting = self.connecting = False
        self.recording = None
        self.stopping_recording = False
        self.recording_directory = Path("outputs/trial-studio/recordings")
        self.recording_message = tk.StringVar(value=f"Folder: {self.recording_directory}")
        self.checkpoints = [spec for spec in discover_checkpoints() if args.simulate or spec.path]
        self.model_kinds = tuple(kind for kind in MODELS if args.simulate or kind != "demo")
        self.model_checkpoints = []
        self.rest_path = args.rest_pose or args.reference / (
            "studio_sim_rest.json" if args.simulate else "rest_pose.json"
        )
        self.frame_images = {}
        self.camera_labels = {}
        self.phase = tk.StringVar()
        self.clock = tk.StringVar()
        self.notice = tk.StringVar()
        self.warning = tk.StringVar()
        self.rest_status = tk.StringVar()
        self.emergency_status = tk.StringVar()
        self.loaded_status = tk.StringVar()
        self.feedback = tk.StringVar()
        self.local_message = tk.StringVar()

        self.rim = tk.Frame(root, background=PAUSE, padx=4, pady=4)
        self.rim.pack(fill="both", expand=True)
        body = ttk.Frame(self.rim, padding=(14, 10))
        body.pack(fill="both", expand=True)
        self.build_header(body)
        layout = ttk.Frame(body)
        layout.pack(fill="both", expand=True, pady=(8, 0))
        sidebar = ttk.Frame(layout, width=300)
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        sidebar.pack_propagate(False)
        self.build_connection(sidebar)
        self.build_policy(sidebar)
        self.build_poses(sidebar)
        self.build_cycle(sidebar)
        workspace = ttk.Frame(layout)
        workspace.pack(side="left", fill="both", expand=True)
        self.build_feedback(workspace)
        self.timeline = Timeline(workspace)
        self.timeline.pack(fill="both", expand=True)

        self.select_model("demo" if args.simulate else "diffusion")
        if args.checkpoint is not None:
            self.choose_directory(args.checkpoint)
        self.session = Session()
        self.refresh()
        if args.simulate:
            self.connect()
            if self.checkpoint_picker.current() >= 0:
                self.load()
        root.bind("<Escape>", lambda _: self.command("pause"))
        root.protocol("WM_DELETE_WINDOW", self.close)

    def build_header(self, parent):
        header = ttk.Frame(parent)
        header.pack(fill="x")
        ttk.Label(header, text="SO-101 / Trial Studio", font=("TkDefaultFont", 23, "bold")).pack(
            side="left"
        )
        ttk.Label(
            header,
            text="SIMULATION · NO HARDWARE" if self.args.simulate else "SO-101 FOLLOWER",
            foreground=MUTED,
        ).pack(side="left", padx=12, pady=(7, 0))
        ttk.Label(header, textvariable=self.clock, font=("TkFixedFont", 15)).pack(side="right")
        self.phase_badge = tk.Label(
            header,
            textvariable=self.phase,
            bg=PAUSE,
            fg=PLOT,
            font=("TkDefaultFont", 11, "bold"),
            padx=12,
            pady=4,
        )
        self.phase_badge.pack(side="right", padx=14)
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(8, 5))
        self.play_button = ttk.Button(bar, style="Play.TButton", command=self.play)
        self.play_button.pack(side="left", padx=(0, 5))
        self.pause_button = ttk.Button(
            bar, text="Pause (Esc)", style="Pause.TButton", command=lambda: self.command("pause")
        )
        self.pause_button.pack(side="left", padx=(0, 12))
        self.finish_button = ttk.Button(
            bar, text="Finish / Rest", command=lambda: self.command("finish")
        )
        self.finish_button.pack(side="left", padx=(0, 5))
        self.emergency_button = ttk.Button(
            bar,
            text="Emergency Return via Waypoint",
            command=lambda: self.command("emergency_return"),
        )
        self.emergency_button.pack(side="left")
        self.export_button = ttk.Button(bar, text="Export CSV…", command=self.export)
        self.export_button.pack(side="right")
        ttk.Label(parent, textvariable=self.notice, font=("TkDefaultFont", 11, "bold")).pack(
            anchor="w"
        )
        ttk.Label(parent, textvariable=self.warning, foreground=PAUSE, wraplength=1060).pack(
            anchor="w"
        )
        ttk.Label(parent, textvariable=self.local_message, foreground=MUTED, wraplength=1060).pack(
            anchor="w"
        )

    def build_connection(self, parent):
        frame = panel(parent, "01   CONNECTION")
        fields = ttk.Frame(frame, style="Panel.TFrame")
        fields.pack(fill="x")
        self.port = tk.StringVar(value=self.args.port)
        self.workspace = tk.StringVar(value=str(self.args.workspace))
        self.wrist = tk.StringVar(value=str(self.args.wrist))
        self.connection_fields = []
        if not self.args.simulate:
            ttk.Label(fields, text="Port (blank = auto)", style="Muted.TLabel").grid(
                row=0, column=0, sticky="w"
            )
            port = ttk.Entry(fields, textvariable=self.port, width=16)
            port.grid(row=0, column=1, columnspan=3, sticky="ew")
            ttk.Label(fields, text="Workspace camera", style="Muted.TLabel").grid(
                row=1, column=0, sticky="w"
            )
            workspace = ttk.Entry(fields, textvariable=self.workspace, width=4)
            workspace.grid(row=1, column=1, padx=4, pady=3)
            ttk.Label(fields, text="Wrist", style="Muted.TLabel").grid(row=1, column=2, padx=3)
            wrist = ttk.Entry(fields, textvariable=self.wrist, width=4)
            wrist.grid(row=1, column=3)
            self.connection_fields = [port, workspace, wrist]
        actions = ttk.Frame(frame, style="Panel.TFrame")
        actions.pack(fill="x", pady=(3, 0))
        self.connect_button = ttk.Button(actions, width=0, command=self.connect)
        self.connect_button.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.torque_button = ttk.Button(actions, width=0, command=self.toggle_torque)
        self.torque_button.pack(side="left", fill="x", expand=True)

    def build_policy(self, parent):
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=(10, 8))
        frame.pack(fill="x", pady=(0, 7))
        header = ttk.Frame(frame, style="Panel.TFrame")
        header.pack(fill="x", pady=(0, 5))
        ttk.Label(header, text="02   POLICY", style="Heading.TLabel").pack(side="left")
        self.model_picker = ttk.Combobox(
            header,
            state="readonly",
            width=11,
            values=[MODELS[kind] for kind in self.model_kinds],
        )
        self.model_picker.pack(side="right")
        self.model_picker.bind("<<ComboboxSelected>>", lambda _: self.select_model(self.model_kind))
        row = ttk.Frame(frame, style="Panel.TFrame")
        row.pack(fill="x")
        self.checkpoint_picker = ttk.Combobox(row, state="readonly", width=1)
        self.checkpoint_picker.pack(side="left", fill="x", expand=True)
        self.checkpoint_picker.bind("<<ComboboxSelected>>", lambda _: self.settings_changed())
        self.browse_button = ttk.Button(row, text="Browse…", width=0, command=self.choose_directory)
        self.browse_button.pack(side="right", padx=(4, 0))

        fields = ttk.Frame(frame, style="Panel.TFrame")
        fields.pack(fill="x", pady=(4, 2))
        fields.columnconfigure(0, weight=1)
        self.steps = tk.StringVar()
        self.device = tk.StringVar()
        self.specific = tk.StringVar()
        self.specific_label = tk.StringVar()
        self.setting_fields = []
        for index, (label, variable) in enumerate(
            (
                ("Actions per chunk", self.steps),
                ("Device", self.device),
                (None, self.specific),
            )
        ):
            caption = ttk.Label(
                fields,
                text=label,
                textvariable=self.specific_label if label is None else None,
                style="Muted.TLabel",
            )
            caption.grid(row=index, column=0, sticky="w", pady=2)
            if label is None:
                self.specific_caption = caption
            entry = ttk.Entry(fields, textvariable=variable, width=10)
            entry.grid(row=index, column=1, sticky="e", pady=2)
            self.setting_fields.append(entry)
            variable.trace_add("write", lambda *_: self.last_display_invalidated())
        self.load_button = ttk.Button(frame, text="Load checkpoint", command=self.load)
        self.load_button.pack(fill="x", pady=3)
        ttk.Label(
            frame, textvariable=self.loaded_status, style="Muted.TLabel", wraplength=275
        ).pack(anchor="w")

    def build_poses(self, parent):
        frame = panel(parent, "03   RETURN POSES")
        ttk.Label(frame, textvariable=self.rest_status, style="Panel.TLabel", wraplength=275).pack(
            anchor="w"
        )
        row = ttk.Frame(frame, style="Panel.TFrame")
        row.pack(fill="x", pady=(3, 8))
        self.pose_buttons = []
        for label, command in (
            ("Capture", "capture_rest"),
            ("Saved", "saved_rest"),
            ("Episode mean", "episode_rest"),
        ):
            button = ttk.Button(
                row,
                text=label,
                width=0,
                command=lambda action=command: self.command(action, self.rest_path),
            )
            button.pack(side="left", fill="x", expand=True, padx=(0, 3))
            self.pose_buttons.append(button)
        ttk.Label(frame, textvariable=self.emergency_status, style="Panel.TLabel").pack(anchor="w")
        button = ttk.Button(
            frame,
            text="Capture emergency waypoint",
            command=lambda: self.command("capture_emergency"),
        )
        button.pack(fill="x", pady=(3, 6))
        self.pose_buttons.append(button)

    def build_cycle(self, parent):
        frame = panel(parent, "04   AUTO CYCLE")
        self.cycle_enabled = tk.BooleanVar(value=False)
        self.rest_delay = tk.StringVar(value="1.0")
        self.resume_delay = tk.StringVar(value="3.0")
        self.cycle_button = ttk.Checkbutton(
            frame, text="Rest and replay after release", variable=self.cycle_enabled
        )
        self.cycle_button.pack(anchor="w")
        fields = ttk.Frame(frame, style="Panel.TFrame")
        fields.pack(fill="x", pady=(4, 0))
        self.cycle_fields = []
        for row, (label, variable) in enumerate(
            (
                ("Rest after release (s)", self.rest_delay),
                ("Replay after rest (s)", self.resume_delay),
            )
        ):
            ttk.Label(fields, text=label, style="Muted.TLabel").grid(row=row, column=0, sticky="w")
            entry = ttk.Entry(fields, textvariable=variable, width=6)
            entry.grid(row=row, column=1, sticky="e", pady=1)
            self.cycle_fields.append(entry)
        fields.columnconfigure(0, weight=1)

    def cycle_settings(self):
        try:
            return CycleSettings(
                self.cycle_enabled.get(),
                float(self.rest_delay.get()),
                float(self.resume_delay.get()),
            )
        except ValueError as exc:
            raise ValueError(
                f"Check the auto-cycle delays: {exc}"
                if "Cycle delays" in str(exc)
                else "Check the auto-cycle delays: enter numbers of seconds."
            ) from exc

    def play(self):
        try:
            cycle = self.cycle_settings()
        except ValueError as exc:
            self.local_message.set(str(exc))
            return
        self.command("play", cycle)

    def build_feedback(self, parent):
        band = ttk.Frame(parent, style="Panel.TFrame", padding=9)
        band.pack(side="bottom", fill="x", pady=(7, 0))
        previews = ttk.Frame(band, style="Panel.TFrame")
        previews.pack(fill="x")
        for view in VIEWS:
            tile = ttk.Frame(previews, style="Panel.TFrame")
            tile.pack(side="left", padx=(0, 8))
            ttk.Label(tile, text=view.upper(), style="Muted.TLabel").pack(anchor="w")
            camera = tk.Canvas(tile, width=152, height=114, bg=PLOT, highlightthickness=0)
            camera.pack(pady=(3, 0))
            self.camera_labels[view] = camera
        ttk.Label(previews, text="SERVO FEEDBACK", style="Heading.TLabel").pack(
            anchor="nw", pady=(0, 5)
        )
        ttk.Label(previews, textvariable=self.feedback, style="Muted.TLabel", justify="left").pack(
            anchor="nw"
        )

        bar = ttk.Frame(band, style="Panel.TFrame")
        bar.pack(fill="x", pady=(5, 0))
        self.record_views = {view: tk.BooleanVar(value=True) for view in VIEWS}
        self.record_view_buttons = []
        for view, variable in self.record_views.items():
            button = ttk.Checkbutton(
                bar,
                text=view.title(),
                variable=variable,
                command=lambda: self.update_recording_controls(self.session.status),
            )
            button.pack(side="left", padx=(0, 6))
            self.record_view_buttons.append(button)
        self.record_button = ttk.Button(bar, command=self.toggle_recording)
        self.record_button.pack(side="left", padx=(4, 4))
        self.record_folder_button = ttk.Button(
            bar, text="Save to…", command=self.choose_recording_folder
        )
        self.record_folder_button.pack(side="left")
        ttk.Label(
            band, textvariable=self.recording_message, style="Muted.TLabel", wraplength=650
        ).pack(anchor="w")

    def choose_recording_folder(self):
        if self.session.status.mode != "paused" or self.recording is not None:
            return
        directory = filedialog.askdirectory(
            parent=self.root,
            title="Choose camera recording folder",
            initialdir=self.recording_directory if self.recording_directory.is_dir() else Path.cwd(),
            mustexist=True,
        )
        if directory:
            self.recording_directory = Path(directory)
            self.recording_message.set(f"Folder: {self.recording_directory}")

    def toggle_recording(self):
        status = self.session.status
        if self.recording is not None:
            if self.stopping_recording or self.recording.stopped.is_set():
                return
            self.stopping_recording = True
            self.session.request("stop_recording")
        else:
            views = tuple(view for view, selected in self.record_views.items() if selected.get())
            if not (views and status.connected and status.frames and not status.fault):
                return
            self.recording = CameraRecording(
                self.recording_directory, views, round(1 / POLICY_PERIOD)
            )
            self.recording_message.set(f"● Recording {' + '.join(views)}")
            self.session.request("start_recording", self.recording)
        self.update_recording_controls(status)

    def poll_recording(self):
        recording = self.recording
        if recording is None or not recording.result.done():
            return
        self.recording = None
        self.stopping_recording = False
        error = recording.result.exception()
        if error is not None:
            self.recording_message.set(f"Recording failed: {error}")
            if self.closing:
                messagebox.showerror("Camera recording failed", str(error), parent=self.root)
        else:
            paths = recording.result.result()
            saved = str(paths[0]) if len(paths) == 1 else f"{len(paths)} MP4s to {paths[0].parent}"
            dropped = f" ({recording.dropped} frames dropped)" if recording.dropped else ""
            self.recording_message.set(f"Saved {saved}{dropped}")

    def update_recording_controls(self, status):
        active = self.recording is not None
        saving = active and (self.stopping_recording or self.recording.stopped.is_set())
        ready = status.connected and not status.fault and bool(status.frames)
        selected = any(variable.get() for variable in self.record_views.values())
        self.record_button.configure(
            text="Saving…" if saving else "Stop recording" if active else "Record",
            style="Pause.TButton" if active else "TButton",
        )
        if saving:
            self.recording_message.set("Saving camera recording…")
        self.enable(self.record_button, not saving and (active or (ready and selected)))
        self.enable(self.record_folder_button, not active and status.mode == "paused")
        for button in self.record_view_buttons:
            self.enable(button, not active)

    def last_display_invalidated(self):
        self.last_display = None

    def command(self, action, value=None):
        self.local_message.set("")
        self.session.request(action, value)

    def connect(self):
        if self.connecting:
            return
        if self.session.status.connected:
            self.command("disconnect")
            return
        try:
            options = Connection(
                self.args.simulate,
                self.args.reference,
                self.port.get().strip(),
                int(self.workspace.get()),
                int(self.wrist.get()),
                self.args.robot_id,
                self.args.calibration_dir,
            )
        except ValueError:
            self.local_message.set("Camera indices must be integers.")
            return
        self.connecting = True
        self.connect_button.configure(text="Connecting…", state="disabled")
        self.command("connect", options)

    @property
    def model_kind(self):
        return self.model_kinds[self.model_picker.current()]

    @property
    def selected_checkpoint(self):
        index = self.checkpoint_picker.current()
        return self.model_checkpoints[index] if index >= 0 else None

    def select_model(self, kind, selected=None):
        self.model_picker.current(self.model_kinds.index(kind))
        self.model_checkpoints = checkpoints_for_model(self.checkpoints, kind)
        counts = Counter(spec.checkpoint_label for spec in self.model_checkpoints)
        self.checkpoint_picker.configure(
            values=[
                spec.checkpoint_label
                if counts[spec.checkpoint_label] == 1
                else f"{spec.checkpoint_label} · {spec.path}"
                for spec in self.model_checkpoints
            ]
        )
        if self.model_checkpoints:
            self.checkpoint_picker.current(
                self.model_checkpoints.index(selected) if selected else 0
            )
        else:
            self.checkpoint_picker.set("")
        self.settings_changed()

    def choose_directory(self, path=None):
        directory = path or filedialog.askdirectory(
            parent=self.root, title="Select local pretrained_model folder"
        )
        if not directory:
            return
        try:
            spec = Checkpoint.read(directory)
        except (ValueError, OSError, KeyError) as exc:
            self.local_message.set(f"Cannot open checkpoint: {exc}")
            return
        self.checkpoints = [entry for entry in self.checkpoints if entry.path != spec.path]
        self.checkpoints.append(spec)
        self.local_message.set("")
        self.select_model(spec.kind, spec)

    def settings_changed(self):
        spec = self.selected_checkpoint
        self.steps.set(str(spec.steps) if spec else "")
        self.device.set(spec.device if spec else "")
        if spec is not None and spec.kind == "diffusion":
            self.specific_label.set("Denoising steps")
            self.specific.set(str(spec.inference_steps))
        elif spec and spec.kind == "act":
            self.specific_label.set("ACT ensemble (optional)")
            self.specific.set("" if spec.ensemble is None else str(spec.ensemble))
        else:
            self.specific.set("")
        if spec and spec.path:
            self.specific_caption.grid()
            self.setting_fields[2].grid()
        else:
            self.specific_caption.grid_remove()
            self.setting_fields[2].grid_remove()

    def settings(self):
        spec = self.selected_checkpoint
        if spec is None:
            raise ValueError("Select a local policy checkpoint first.")
        specific = self.specific.get().strip()
        spec = replace(
            spec,
            steps=int(self.steps.get()),
            device=self.device.get().strip() or spec.device,
            inference_steps=int(specific) if spec.kind == "diffusion" else None,
            ensemble=float(specific) if spec.kind == "act" and specific else None,
        )
        spec.validate()
        return spec

    def load(self):
        try:
            spec = self.settings()
        except ValueError as exc:
            self.local_message.set(f"Check the policy settings: {exc}")
            return
        self.load_button.configure(state="disabled")
        self.play_button.configure(state="disabled")
        self.command("load", spec)

    def toggle_torque(self):
        status = self.session.status
        if not status.torque:
            self.command("hold")
        elif self.args.simulate or messagebox.askyesno(
            "Release motor torque?",
            "Fully support the arm before releasing torque. It can fall. "
            "Keep supporting it until you select Hold Here and verify it is holding.",
            parent=self.root,
            default="no",
        ):
            self.command("release")

    def export(self):
        trace = self.session.status.trace
        name = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export full motor trace",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile=f"{trace.spec.kind}-motor-trace.csv",
        )
        if not name:
            return
        self.exporting = True
        self.last_display = None
        self.local_message.set("Exporting the full trace…")

        def write():
            try:
                trace.export(Path(name))
            except OSError as exc:
                self.export_results.put(f"Export failed: {exc}")
            else:
                self.export_results.put(f"Exported {name}")

        Thread(target=write, name="CSV export").start()

    @staticmethod
    def enable(widget, condition):
        widget.state(["!disabled" if condition else "disabled"])

    def update_controls(self, status):
        paused = status.mode == "paused"
        running = status.mode == "running"
        healthy = status.connected and not status.fault
        self.rim.configure(background=ACCENT if running else PAUSE)
        self.phase_badge.configure(bg=ACCENT if running else PAUSE)
        self.phase.set("● RUN" if running else "● PAUSE")
        self.notice.set(status.notice)
        self.warning.set(status.warning or (" " if self.args.simulate else CUTOFF_REMINDER))
        self.rest_status.set(f"Rest: {status.rest or 'not set'}")
        self.emergency_status.set(
            "Emergency waypoint: captured"
            if status.emergency
            else "Emergency waypoint: teach first"
        )
        if self.connecting and (status.connected or status.warning):
            self.connecting = False
        if not self.connecting:
            self.connect_button.configure(text="Disconnect" if status.connected else "Connect")
        self.enable(self.connect_button, paused and not self.connecting)
        for entry in self.connection_fields:
            self.enable(entry, paused and not status.connected and not self.connecting)
        self.torque_button.configure(text="Release torque" if status.torque else "Hold here")
        for button in [*self.pose_buttons, self.torque_button]:
            self.enable(button, healthy and paused)
        self.enable(self.pause_button, not paused or status.restarting)
        self.enable(self.cycle_button, paused)
        for entry in self.cycle_fields:
            self.enable(entry, paused)
        self.enable(self.finish_button, healthy and bool(status.rest) and (paused or running))
        self.enable(
            self.emergency_button, healthy and paused and bool(status.rest) and status.emergency
        )
        self.enable(
            self.export_button, paused and status.trace.spec is not None and not self.exporting
        )
        editable = paused and not status.busy
        self.model_picker.configure(state="readonly" if editable else "disabled")
        self.checkpoint_picker.configure(
            state="readonly" if editable and self.model_checkpoints else "disabled"
        )
        selected = self.selected_checkpoint
        self.enable(self.browse_button, editable)
        self.enable(self.load_button, editable and selected is not None)
        for entry, enabled in zip(
            self.setting_fields, (selected, selected and selected.path, selected and selected.path)
        ):
            self.enable(entry, editable and enabled)
        try:
            applied = (
                status.policy_settings is not None and self.settings() == status.policy_settings
            )
        except ValueError:
            applied = False
        if status.busy:
            self.loaded_status.set("Loading on the inference worker…")
        elif selected is None:
            self.loaded_status.set(
                f"No {MODELS[self.model_kind]} checkpoint found · Browse to select"
            )
        elif status.policy and not applied:
            self.loaded_status.set("Settings changed · load to apply")
        else:
            self.loaded_status.set(status.policy or "No checkpoint loaded")
        label = (
            "Continue Return"
            if status.return_pending
            else "Continue"
            if status.resumable and paused
            else "Play Policy"
        )
        self.play_button.configure(text=label)
        self.enable(
            self.play_button,
            healthy
            and paused
            and (status.return_pending or (applied and bool(status.rest) and status.emergency)),
        )

    def update_feedback(self, status):
        index = self.timeline.index
        if status.measured:
            joint = JOINTS[index]
            unit = "%" if joint == "gripper" else "°"
            feedback = f"{joint}: {status.measured[index]:.2f}{unit}\n"
        else:
            feedback = "No encoder data\n"
        if status.gains:
            feedback += "Firmware P / I / D: " + " / ".join(
                str(term[joint]) for term in status.gains
            )
        elif status.connected and self.args.simulate:
            feedback += "Simulated position response"
        feedback += "\n" + (
            "Torque on" if status.torque else "Torque off" if status.connected else "Not connected"
        )
        self.feedback.set(feedback)
        if status.frames is not self.last_frames:
            self.last_frames = status.frames
            for view, canvas in self.camera_labels.items():
                canvas.delete("all")
                if self.args.simulate or view not in status.frames:
                    message = "Simulated input" if self.args.simulate else "No preview"
                    canvas.create_text(76, 57, text=message, fill=MUTED)
                else:
                    self.frame_images[view] = ImageTk.PhotoImage(
                        Image.fromarray(status.frames[view]).resize(
                            (152, 114), Image.Resampling.BILINEAR
                        )
                    )
                    canvas.create_image(76, 57, image=self.frame_images[view])

    def refresh(self):
        if self.closing:
            return
        try:
            message = self.export_results.get_nowait()
        except Empty:
            pass
        else:
            self.exporting = False
            self.local_message.set(message)
            self.last_display = None
        status = self.session.status
        key = (
            status.mode,
            status.notice,
            status.warning,
            status.connected,
            status.fault,
            status.busy,
            status.rest,
            status.emergency,
            status.torque,
            status.policy,
            status.policy_settings,
            status.resumable,
            status.return_pending,
            status.restarting,
            status.trace,
        )
        if key != self.last_display:
            self.last_display = key
            self.update_controls(status)
        self.poll_recording()
        self.update_recording_controls(status)
        self.clock.set(f"{status.elapsed:07.2f} s")
        self.timeline.refresh(status)
        self.update_feedback(status)
        self.root.after(100, self.refresh)

    def close(self):
        if not self.closing:
            self.closing = True
            self.session.request("close")
            self.notice.set("Closing · holding if motion was active…")
        if self.session.thread.is_alive():
            self.root.after(50, self.close)
        else:
            self.poll_recording()
            if self.recording is not None:
                self.notice.set("Closing · saving camera recording…")
                self.root.after(50, self.close)
            else:
                self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="Do not connect to hardware")
    parser.add_argument("--port", default="", help="Serial port; blank for auto-detection")
    parser.add_argument("--workspace", type=int, default=0, help="Workspace camera index")
    parser.add_argument("--wrist", type=int, default=1, help="Wrist camera index")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm")
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("data/blue-cube"))
    parser.add_argument("--rest-pose", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    root = tk.Tk()
    root.title("SO-101 Trial Studio")
    root.geometry("1180x780")
    root.minsize(1070, 725)
    theme(root)
    studio = Studio(root, args)
    signal.signal(signal.SIGINT, lambda *_: root.after(0, studio.close))
    signal.signal(signal.SIGTERM, lambda *_: root.after(0, studio.close))
    root.mainloop()


if __name__ == "__main__":
    main()
