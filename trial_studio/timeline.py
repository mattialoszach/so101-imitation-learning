"""Scrubbable, pause-aware view of control signals and policy handoffs."""

import tkinter as tk
from itertools import groupby
from tkinter import ttk

from .backends import JOINTS

BG = "#111925"
PANEL = "#182334"
PLOT = "#101824"
TEXT = "#ebf2fa"
MUTED = "#a1b2c8"
GRID = "#28384e"
ACCENT = "#49dbaf"
PAUSE = "#f8b760"
READY = "#d3dbec"
TAKEOVER = "#c8ed83"
BLEND = "#25314b"

SERIES = {
    "desired": ("Control target", "#cb9bff", (4, 3)),
    "waypoint": ("Rate-limited waypoint", "#4edbf4", ()),
    "sent": ("Sent goal", "#ffc76e", (2, 3)),
    "measured": ("Encoder (PID response)", "#6ae5a0", ()),
    "error": ("Goal − encoder", "#f58f9d", (3, 3)),
    "raw_desired": ("Raw policy target", "#f7a4df", (2, 2)),
}
WINDOWS = {"2 s": 2, "5 s": 5, "15 s": 15, "60 s": 60, "Entire run": None}
READOUT = dict(zip(SERIES, ("Target", "Waypoint", "Sent", "Encoder", "Error", "Raw")))


class Timeline(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style="Panel.TFrame", padding=12)
        self.joint = tk.StringVar(value=JOINTS[0])
        self.window = tk.StringVar(value="15 s")
        self.follow = tk.BooleanVar(value=True)
        self.cursor = tk.DoubleVar(value=0.0)
        self.readout = tk.StringVar(value="Start a policy to record motor commands.")
        self.chunk_readout = tk.StringVar()
        self.visible = {key: tk.BooleanVar(value=key != "raw_desired") for key in SERIES}
        self.show_chunks = tk.BooleanVar(value=True)
        self.status = None
        self.last_draw = None
        self.updating_cursor = False
        self.bounds = (0, 1)

        title = ttk.Frame(self, style="Panel.TFrame")
        title.pack(fill="x")
        ttk.Label(title, text="CONTROL TIMELINE", style="Heading.TLabel").pack(side="left")
        ttk.Checkbutton(title, text="Follow live", variable=self.follow, command=self.redraw).pack(
            side="right"
        )
        for variable, values, width in (
            (self.window, tuple(WINDOWS), 11),
            (self.joint, JOINTS, 15),
        ):
            selector = ttk.Combobox(
                title, textvariable=variable, values=values, state="readonly", width=width
            )
            selector.pack(side="right", padx=(0, 8))
            selector.bind("<<ComboboxSelected>>", lambda _: self.redraw())

        legend = ttk.Frame(self, style="Panel.TFrame")
        legend.pack(fill="x", pady=(7, 6))
        diagnostics = ttk.Frame(self, style="Panel.TFrame")
        diagnostics.pack(fill="x", pady=(0, 6))
        ttk.Checkbutton(
            diagnostics, text="Chunk markers", variable=self.show_chunks, command=self.redraw
        ).pack(side="left", padx=(0, 8))
        for label, color in (
            ("▼ Ready", READY),
            ("● Takes over", TAKEOVER),
            ("▰ Blend", "#9ea8d3"),
        ):
            tk.Label(diagnostics, text=label, bg=PANEL, fg=color).pack(side="left", padx=(0, 6))
        ttk.Label(diagnostics, text="Active seconds", style="Muted.TLabel").pack(side="right")
        for key, (label, color, _) in SERIES.items():
            button = tk.Checkbutton(
                diagnostics if key == "raw_desired" else legend,
                text=label,
                variable=self.visible[key],
                command=self.redraw,
                bg=PANEL,
                fg=color,
                activebackground=PANEL,
                activeforeground=color,
                selectcolor=PLOT,
                highlightthickness=0,
                borderwidth=0,
                padx=3,
            )
            button.pack(side="left", padx=(0, 5))

        self.canvas = tk.Canvas(self, bg=PLOT, highlightthickness=0, height=230)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.redraw())
        for event in ("<Button-1>", "<B1-Motion>"):
            self.canvas.bind(event, self.point)
        self.scale = ttk.Scale(self, variable=self.cursor, from_=0, to=1, command=self.scrub)
        self.scale.pack(fill="x", pady=(4, 0))
        ttk.Label(self, textvariable=self.readout, style="Muted.TLabel").pack(
            anchor="w", pady=(4, 0)
        )
        ttk.Label(self, textvariable=self.chunk_readout, style="Muted.TLabel", width=1).pack(
            fill="x"
        )

    @property
    def index(self):
        return JOINTS.index(self.joint.get())

    def point(self, event):
        if self.status is None:
            return
        first, last = self.bounds
        fraction = max(0.0, min(1.0, (event.x - 56) / max(1, self.canvas.winfo_width() - 74)))
        self.scrub(str(min(self.status.elapsed, first + fraction * (last - first))))

    def scrub(self, seconds):
        if self.updating_cursor:
            return
        self.cursor.set(float(seconds))
        self.follow.set(False)
        self.redraw()

    def refresh(self, status):
        self.status = status
        key = (status.trace, status.elapsed)
        if self.last_draw != key:
            if self.last_draw is None or status.trace is not self.last_draw[0]:
                self.follow.set(True)
            self.last_draw = key
            self.redraw()

    def redraw(self):
        if self.status is None:
            return
        canvas = self.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 120 or height < 75:
            return
        elapsed = self.status.elapsed
        cursor = elapsed if self.follow.get() else min(self.cursor.get(), elapsed)
        self.updating_cursor = True
        self.scale.configure(to=max(elapsed, 0.001))
        self.cursor.set(cursor)
        self.updating_cursor = False
        window = WINDOWS[self.window.get()]
        last = elapsed if window is None or self.follow.get() else min(elapsed, cursor + window / 2)
        first = max(0, last - window) if window else 0
        last = max(last, first + 0.1)
        self.bounds = (first, last)
        samples = self.status.trace.snapshot(first, last)
        active = [key for key in SERIES if self.visible[key].get()]
        joint = self.index
        grouped = []
        low, high = float("inf"), -float("inf")
        stride = max(1, len(samples) // (width * 2))
        for _, rows in groupby(samples, key=lambda row: row.segment):
            segment = list(rows)
            display = segment[::stride]
            if display[-1] is not segment[-1]:
                display.append(segment[-1])
            curves = {}
            for key in active:
                values = (
                    ((row.seconds, row.sent[joint] - row.measured[joint]) for row in display)
                    if key == "error"
                    else (
                        (row.seconds, value[joint])
                        for row in display
                        if (value := getattr(row, key)) is not None
                    )
                )
                points = list(values)
                if points:
                    curves[key] = points
                    low = min(low, min(value for _, value in points))
                    high = max(high, max(value for _, value in points))
            grouped.append((segment, curves))
        if low > high:
            low, high = -1, 1
        margin = max(1, (high - low) * 0.08)
        low, high = low - margin, high + margin
        show_chunks = self.show_chunks.get()
        left, top, right, bottom = 56, 26 if show_chunks else 18, width - 18, height - 29

        def horizontal(seconds):
            return left + (right - left) * (seconds - first) / (last - first)

        def vertical(value):
            return bottom - (bottom - top) * (value - low) / (high - low)

        canvas.delete("all")
        unit = "%" if joint == len(JOINTS) - 1 else "°"
        if show_chunks:
            for segment, _ in grouped:
                index = 0
                for blended, span in groupby(
                    segment, key=lambda row: row.chunk_new_weight not in (None, 1.0)
                ):
                    start = segment[index]
                    index += sum(1 for _ in span)
                    if blended:
                        end = segment[min(index, len(segment) - 1)].seconds
                        canvas.create_rectangle(
                            horizontal(start.seconds),
                            top,
                            horizontal(end),
                            bottom,
                            fill=BLEND,
                            outline="",
                        )
        for tick in range(5):
            value = low + (high - low) * tick / 4
            y_coord = vertical(value)
            canvas.create_line(left, y_coord, right, y_coord, fill=GRID)
            canvas.create_text(left - 6, y_coord, text=f"{value:.1f}{unit}", fill=MUTED, anchor="e")
        for tick in range(6):
            seconds = first + (last - first) * tick / 5
            x_coord = horizontal(seconds)
            canvas.create_line(x_coord, top, x_coord, bottom, fill=GRID)
            canvas.create_text(x_coord, bottom + 13, text=f"{seconds:.1f}", fill=MUTED)
        if show_chunks:
            for row in samples:
                if row.chunk_takeover_time is not None and first <= row.chunk_takeover_time <= last:
                    x_coord = horizontal(row.chunk_takeover_time)
                    canvas.create_line(x_coord, top, x_coord, bottom, fill="#60774a", dash=(3, 4))
                    canvas.create_oval(x_coord - 3, 14, x_coord + 3, 20, fill=TAKEOVER, outline="")
                if row.chunk_ready is not None and first <= row.chunk_ready.seconds <= last:
                    x_coord = horizontal(row.chunk_ready.seconds)
                    canvas.create_polygon(
                        x_coord - 4, 4, x_coord + 4, 4, x_coord, 11, fill=READY, outline=""
                    )
        for segment, curves in grouped:
            for key, points in curves.items():
                _, color, dash = SERIES[key]
                pixels = [(horizontal(seconds), vertical(value)) for seconds, value in points]
                if len(pixels) > 1:
                    canvas.create_line(*pixels, fill=color, dash=dash, width=2)
                if key == "desired" and len(samples) < width * 2:
                    for row in segment:
                        if row.action_changed:
                            x_coord = horizontal(row.seconds)
                            y_coord = vertical(row.desired[joint])
                            canvas.create_oval(
                                x_coord - 2,
                                y_coord - 2,
                                x_coord + 2,
                                y_coord + 2,
                                fill=color,
                                outline="",
                            )
        if samples:
            x_coord = horizontal(cursor)
            canvas.create_line(x_coord, top, x_coord, bottom, fill=TEXT, dash=(2, 3))
            closest = min(samples, key=lambda row: abs(row.seconds - cursor))
            details = []
            for key in active:
                value = getattr(closest, key)
                if value is not None:
                    suffix = "pp" if unit == "%" and key == "error" else unit
                    details.append(f"{READOUT[key]} {value[joint]:.1f}{suffix}")
            self.readout.set(f"{closest.seconds:.3f} s   /   " + "   ·   ".join(details))
            chunk_details = []
            if closest.chunk_id is not None:
                chunk_details.append(f"Chunk #{closest.chunk_id} / step {closest.chunk_step}")
                if closest.waiting_for_chunk:
                    chunk_details.append("Waiting for next chunk")
                elif closest.chunk_new_weight < 1 and unit != "%":
                    chunk_details.append(f"Blend: {closest.chunk_new_weight:.0%} new")
                if closest.overlap_desired is not None:
                    chunk_details.append(f"Old {closest.overlap_desired[joint]:.1f}{unit}")
                if closest.observation_age is not None:
                    chunk_details.append(f"Obs. age {closest.observation_age * 1000:.0f} ms")
            if closest.chunk_ready is not None:
                chunk_details.append(f"Chunk #{closest.chunk_ready.chunk_id} ready")
            self.chunk_readout.set("   ·   ".join(chunk_details))
        else:
            canvas.create_text(
                (left + right) / 2, (top + bottom) / 2, text="No policy samples yet", fill=MUTED
            )
            self.readout.set("The timeline records only while the policy runs.")
            self.chunk_readout.set("")
