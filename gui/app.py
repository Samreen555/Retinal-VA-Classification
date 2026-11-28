"""Retinal Visual Acuity Predictor - light green and light blue Tkinter GUI.

Run from the project root:
    python gui/app.py
"""

import sys
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.prediction import predict_from_form  # noqa: E402
from gui.validation import CATEGORICAL_OPTIONS, RETINAL_FEATURES  # noqa: E402

# ------------------------------------------------------------------ palette
# light green + light blue theme
BG = "#F0FAF8"            # very light mint background
CARD = "#FFFFFF"
BORDER = "#BFE6DE"        # soft green-blue border
FIELD_BG = "#F7FDFC"
PRIMARY = "#5A8DA6"       # sky blue (buttons, focus)
PRIMARY_HOVER = "#0369A1"
PRIMARY_PRESS = "#075985"
ACCENT = "#10B981"        # fresh green
NEUTRAL_BADGE = "#E0F2FE" # pale blue placeholder badge
SECONDARY_BTN = "#D9F3EC" # light green secondary button
SECONDARY_HOVER = "#BFE9DC"
SECONDARY_PRESS = "#A5DDCB"
TEXT = "#0F3D4C"          # deep teal
MUTED = "#5B8A94"
TRACK = "#DDF3EE"
ERROR = "#E11D48"
SUCCESS = "#059669"

CLASS_ORDER = ["0-35", "36-52", "53-69", "ge70"]
CLASS_COLORS = {
    "0-35": "#F43F5E",    # rose
    "36-52": "#F59E0B",   # amber
    "53-69": "#0EA5E9",   # sky blue
    "ge70": "#10B981",    # green
}
CLASS_TITLES = {
    "0-35": "VA group 0-35",
    "36-52": "VA group 36-52",
    "53-69": "VA group 53-69",
    "ge70": "VA group 70+",
}

FIELD_LABELS = {
    "Eye": "Eye",
    "FirstTreatedEye": "First treated eye",
    "Gender": "Gender",
    "grouped_ethnicity": "Ethnicity",
    "grouped_age": "Age group",
    "DaysSinceBaseline": "Days since baseline",
}
RETINAL_LABELS = {
    "Neurosensory": "Neurosensory",
    "RPE": "RPE",
    "IRF": "IRF",
    "SRF": "SRF",
    "SHRM": "SHRM",
    "Drusenoid_PED": "Drusenoid PED",
    "Serous_PED": "Serous PED",
    "Fibrovascular_PED": "Fibrovascular PED",
}
EXAMPLE = {
    "Eye": "Right", "FirstTreatedEye": "Right", "Gender": "Female",
    "grouped_ethnicity": "White", "grouped_age": "ge80", "DaysSinceBaseline": "120",
    "Neurosensory": "6200000", "RPE": "540000", "IRF": "35000", "SRF": "47000",
    "SHRM": "67000", "Drusenoid_PED": "43000", "Serous_PED": "700",
    "Fibrovascular_PED": "230000",
}


# ------------------------------------------------------------------ helpers
def pick_font(*names):
    available = set(tkfont.families())
    return next((n for n in names if n in available), "TkDefaultFont")


def blend(c1, c2, t):
    """Linear blend of two #RRGGBB colours."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def draw_pill(canvas, x0, y0, x1, y1, fill):
    r = (y1 - y0) / 2
    canvas.create_oval(x0, y0, x0 + 2 * r, y1, fill=fill, outline=fill)
    canvas.create_oval(x1 - 2 * r, y0, x1, y1, fill=fill, outline=fill)
    canvas.create_rectangle(x0 + r, y0, x1 - r, y1, fill=fill, outline=fill)


def draw_icon(canvas, kind, x, y, s, color, bg):
    """Draw a simple vector icon inside the square (x, y, x+s, y+s).

    kind: "eye" (retina / vision), "patient" (person), "chart" (prediction results).
    `bg` is the background colour, used for the eye's pupil.
    """
    if kind == "eye":
        canvas.create_oval(x, y + s * 0.2, x + s, y + s * 0.8, outline=color, width=2)
        canvas.create_oval(x + s * 0.3, y + s * 0.3, x + s * 0.7, y + s * 0.7, fill=color, outline=color)
        canvas.create_oval(x + s * 0.43, y + s * 0.43, x + s * 0.57, y + s * 0.57, fill=bg, outline=bg)
    elif kind == "patient":
        canvas.create_oval(x + s * 0.3, y + s * 0.04, x + s * 0.7, y + s * 0.46, fill=color, outline=color)
        canvas.create_arc(x + s * 0.1, y + s * 0.56, x + s * 0.9, y + s * 1.3, start=0, extent=180,
                          fill=color, outline=color)
    elif kind == "chart":
        for i, h in enumerate((0.45, 0.75, 1.0)):
            bx = x + s * (0.06 + i * 0.32)
            canvas.create_rectangle(bx, y + s * (1 - h), bx + s * 0.22, y + s, fill=color, outline=color)


class PillButton(tk.Canvas):
    """Rounded, pill-shaped button with a hover effect."""

    def __init__(self, master, text, command, bg, hover, pressed, fg, font, height=46, parent_bg=CARD):
        super().__init__(master, width=14, height=height, bg=parent_bg, highlightthickness=0, cursor="hand2")
        self.text, self.command, self.font, self.fg = text, command, font, fg
        self.colors = (bg, hover, pressed)
        self.state = 0
        self.bind("<Configure>", lambda _e: self._draw())
        self.bind("<Enter>", lambda _e: self._set(1))
        self.bind("<Leave>", lambda _e: self._set(0))
        self.bind("<ButtonPress-1>", lambda _e: self._set(2))
        self.bind("<ButtonRelease-1>", self._release)

    def _set(self, state):
        self.state = state
        self._draw()

    def _release(self, event):
        inside = 0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height()
        self._set(1 if inside else 0)
        if inside:
            self.command()

    def _draw(self):
        self.delete("all")
        w, h = max(self.winfo_width(), 40), max(self.winfo_height(), 20)
        draw_pill(self, 1, 1, w - 1, h - 1, self.colors[self.state])
        self.create_text(w / 2, h / 2, text=self.text, fill=self.fg, font=self.font)


class ResultBadge(tk.Canvas):
    """Big rounded badge that shows the predicted class."""

    def __init__(self, master, font, height=78):
        super().__init__(master, width=10, height=height, bg=CARD, highlightthickness=0)
        self.font, self.text, self.bg_color, self.fg_color = font, "", NEUTRAL_BADGE, MUTED
        self.bind("<Configure>", lambda _e: self._draw())

    def set(self, text, bg, fg):
        self.text, self.bg_color, self.fg_color = text, bg, fg
        self._draw()

    def _draw(self):
        self.delete("all")
        w, h = max(self.winfo_width(), 60), max(self.winfo_height(), 30)
        draw_pill(self, 1, 1, w - 1, h - 1, self.bg_color)
        self.create_text(w / 2, h / 2, text=self.text, fill=self.fg_color, font=self.font)


class ProbabilityBars(tk.Canvas):
    """Rounded horizontal bars showing the probability of each VA group."""

    ROW_H = 36

    def __init__(self, master, font_family, **kwargs):
        super().__init__(
            master, width=10, height=self.ROW_H * len(CLASS_ORDER), bg=CARD, highlightthickness=0, **kwargs
        )
        self.font_label = tkfont.Font(family=font_family, size=11)
        self.font_value = tkfont.Font(family=font_family, size=11, weight="bold")
        self._data, self._best = None, None
        self.bind("<Configure>", lambda _e: self.render(self._data, self._best))

    def render(self, probabilities, best=None):
        self._data, self._best = probabilities, best
        self.delete("all")
        width = max(self.winfo_width(), 260)
        label_w, value_w, bar_h = 128, 58, 13
        x0, x1 = label_w + bar_h / 2, width - value_w - bar_h / 2

        for i, cls in enumerate(CLASS_ORDER):
            y = i * self.ROW_H + self.ROW_H / 2
            is_best = cls == best
            font = self.font_value if is_best else self.font_label
            colour = TEXT if is_best else MUTED
            self.create_text(0, y, text=CLASS_TITLES[cls], anchor="w", fill=colour, font=font)
            self.create_line(x0, y, x1, y, width=bar_h, capstyle="round", fill=TRACK)
            if probabilities:
                prob = probabilities.get(cls, 0.0)
                end = x0 + (x1 - x0) * prob
                self.create_line(x0, y, max(end, x0 + 0.1), y, width=bar_h, capstyle="round",
                                 fill=CLASS_COLORS[cls])
                self.create_text(width, y, text=f"{prob * 100:.1f}%", anchor="e", fill=colour, font=font)
            else:
                self.create_text(width, y, text="--", anchor="e", fill=MUTED, font=self.font_label)


# ------------------------------------------------------------------ app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Retinal Visual Acuity Predictor")
        self.configure(bg=BG)

        self.body_font = pick_font("Segoe UI", "Helvetica Neue", "Inter", "DejaVu Sans", "Arial")
        self.title_font = pick_font("Georgia", "Palatino Linotype", "Times New Roman", "DejaVu Serif")
        self.option_add("*Font", (self.body_font, 12))

        self.vars = {}
        self._setup_styles()
        self._build_header()
        self._build_footer()
        self._build_body()
        self.bind("<Return>", lambda _e: self.on_predict())

        # fit the window to the screen so nothing is cut off; the left side scrolls if needed
        self.update_idletasks()
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        width = min(max(self.winfo_reqwidth(), 1240), screen_w - 40)
        height = min(max(self.winfo_reqheight(), 640), screen_h - 100)
        self.geometry(f"{width}x{height}+{(screen_w - width) // 2}+{max((screen_h - height) // 2 - 20, 0)}")
        self.minsize(900, 520)
        self.after(100, self._refresh_scroll)

    # ----------------------------------------------------------- styles
    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        f = self.body_font

        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TSeparator", background=BORDER)

        style.configure(
            "TCombobox", fieldbackground=FIELD_BG, background=SECONDARY_BTN, foreground=TEXT,
            bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, arrowcolor=PRIMARY,
            padding=6, relief="flat",
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", FIELD_BG)],
            selectbackground=[("readonly", FIELD_BG)],
            selectforeground=[("readonly", TEXT)],
            bordercolor=[("focus", PRIMARY)], lightcolor=[("focus", PRIMARY)], darkcolor=[("focus", PRIMARY)],
            background=[("active", SECONDARY_HOVER)],
        )
        style.configure(
            "TEntry", fieldbackground=FIELD_BG, foreground=TEXT, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, padding=6,
        )
        style.map("TEntry", bordercolor=[("focus", PRIMARY)], lightcolor=[("focus", PRIMARY)],
                  darkcolor=[("focus", PRIMARY)])
        style.configure(
            "Vertical.TScrollbar", background=BORDER, troughcolor=BG, bordercolor=BG,
            lightcolor=BORDER, darkcolor=BORDER, arrowcolor=PRIMARY, relief="flat",
        )
        style.map("Vertical.TScrollbar", background=[("active", PRIMARY)])

        self.option_add("*TCombobox*Listbox.font", (f, 12))
        self.option_add("*TCombobox*Listbox.background", "#FFFFFF")
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", PRIMARY)
        self.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")

    # ----------------------------------------------------------- header / footer
    def _build_header(self):
        header = tk.Canvas(self, height=110, highlightthickness=0, bg="#BAE6FD")
        header.pack(fill="x", side="top")

        def paint(_event=None):
            header.delete("all")
            w = max(header.winfo_width(), 400)
            steps = 80
            for i in range(steps):
                colour = blend("#BAE6FD", "#A7F3D0", i / (steps - 1))   # light blue -> light green
                header.create_rectangle(w * i / steps, 0, w * (i + 1) / steps + 1, 110, fill=colour, outline="")
            # soft decorative circles
            for cx, cy, r, c in [(w - 70, 20, 46, "#7DD3FC"), (w - 150, 90, 26, "#6EE7B7"), (w - 30, 95, 18, "#93C5FD")]:
                header.create_oval(cx - r, cy - r, cx + r, cy + r, fill=blend("#BAE6FD", c, 0.55), outline="")
            # logo badge: white circle with an eye icon
            header.create_oval(24, 27, 76, 79, fill="#FFFFFF", outline="")
            draw_icon(header, "eye", 36, 41, 28, PRIMARY_HOVER, "#FFFFFF")
            header.create_text(
                94, 42, anchor="w", text="Retinal Visual Acuity Predictor", fill=TEXT,
                font=(self.title_font, 25, "bold italic"),
            )
            header.create_text(
                96, 80, anchor="w", fill="#2F6B6B", font=(self.body_font, 12),
                text="Enter the patient and retinal details to predict the Visual Acuity group (grouped_VA)",
            )

        header.bind("<Configure>", paint)

    def _build_footer(self):
        footer = tk.Frame(self, bg=BG)
        footer.pack(fill="x", side="bottom", padx=24, pady=(0, 10))
        self.status = tk.Label(footer, text="●  Ready", bg=BG, fg=MUTED, font=(self.body_font, 11), anchor="w")
        self.status.pack(side="left")
        

    # ----------------------------------------------------------- cards
    def _card(self, parent, title, subtitle=None, icon=None):
        """White card with a soft green-blue border. Returns (outer, body, first_free_row)."""
        outer = tk.Frame(parent, bg=BORDER)
        card = tk.Frame(outer, bg=CARD)
        card.pack(fill="both", expand=True, padx=1, pady=1)
        body = tk.Frame(card, bg=CARD)
        body.pack(fill="both", expand=True, padx=18, pady=(12, 14))

        title_row = tk.Frame(body, bg=CARD)
        title_row.grid(row=0, column=0, columnspan=4, sticky="w")
        if icon:
            canvas = tk.Canvas(title_row, width=24, height=24, bg=CARD, highlightthickness=0)
            canvas.pack(side="left", padx=(0, 8))
            draw_icon(canvas, icon, 1, 1, 22, PRIMARY_HOVER, CARD)
        tk.Label(
            title_row, text=title, bg=CARD, fg=TEXT, anchor="w",
            font=(self.title_font, 15, "bold italic"),
        ).pack(side="left")
        row = 1
        if subtitle:
            tk.Label(body, text=subtitle, bg=CARD, fg=MUTED, anchor="w", font=(self.body_font, 11)).grid(
                row=row, column=0, columnspan=4, sticky="w", pady=(1, 0)
            )
            row += 1
        ttk.Separator(body).grid(row=row, column=0, columnspan=4, sticky="ew", pady=(8, 4))
        return outer, body, row + 1

    def _field(self, parent, label, widget_factory, row, col, columns, name):
        cell = tk.Frame(parent, bg=CARD)
        cell.grid(row=row, column=col, sticky="ew", padx=(0, 12 if col < columns - 1 else 0), pady=(4, 4))
        cell.columnconfigure(0, weight=1)
        tk.Label(cell, text=label, bg=CARD, fg=TEXT, anchor="w", font=(self.body_font, 11, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        var = tk.StringVar()
        widget_factory(cell, var).grid(row=1, column=0, sticky="ew", pady=(2, 0))
        self.vars[name] = var

    def _build_body(self):
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=22, pady=(16, 6))
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0, minsize=370)
        body.rowconfigure(0, weight=1)

        # ---------------- left: scrollable inputs
        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        self.scroll_canvas = tk.Canvas(left, width=10, bg=BG, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(left, orient="vertical", command=self.scroll_canvas.yview)
        self.scroll_canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scroll_canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns", padx=(6, 0))

        inner = tk.Frame(self.scroll_canvas, bg=BG)
        window = self.scroll_canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.columnconfigure(0, weight=1)
        inner.bind("<Configure>", lambda _e: self._refresh_scroll())
        self.scroll_canvas.bind("<Configure>", lambda e: self.scroll_canvas.itemconfigure(window, width=e.width))
        self.bind_all("<MouseWheel>", self._on_wheel)
        self.bind_all("<Button-4>", lambda _e: self.scroll_canvas.yview_scroll(-2, "units"))
        self.bind_all("<Button-5>", lambda _e: self.scroll_canvas.yview_scroll(2, "units"))

        # patient card: 3 columns
        outer, card, row = self._card(inner, "Patient and visit information", icon="patient")
        outer.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        for c in range(3):
            card.columnconfigure(c, weight=1, uniform="p")
        fields = list(CATEGORICAL_OPTIONS.items()) + [("DaysSinceBaseline", None)]
        for index, (name, options) in enumerate(fields):
            r, c = divmod(index, 3)
            if options:
                factory = lambda p, v, o=options: ttk.Combobox(p, textvariable=v, values=o, state="readonly")  # noqa: E731
            else:
                factory = lambda p, v: ttk.Entry(p, textvariable=v)  # noqa: E731
            self._field(card, FIELD_LABELS[name], factory, row + r, c, 3, name)

        # retinal card: 4 columns
        outer, card, row = self._card(
            inner, "Retinal measurements",
            "Leave all eight fields blank if no retinal scan is available.",
            icon="eye",
        )
        outer.grid(row=1, column=0, sticky="ew")
        for c in range(4):
            card.columnconfigure(c, weight=1, uniform="r")
        for index, feature in enumerate(RETINAL_FEATURES):
            r, c = divmod(index, 4)
            self._field(card, RETINAL_LABELS[feature], lambda p, v: ttk.Entry(p, textvariable=v),
                        row + r, c, 4, feature)

        # ---------------- right: prediction (always visible)
        outer, card, row = self._card(body, "Prediction", icon="chart")
        outer.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        card.columnconfigure(0, weight=1)

        # buttons first, so they are always visible even on small screens
        buttons = tk.Frame(card, bg=CARD)
        buttons.grid(row=row, column=0, columnspan=4, sticky="ew", pady=(6, 10))
        buttons.columnconfigure(0, weight=1, uniform="b")
        buttons.columnconfigure(1, weight=1, uniform="b")
        PillButton(buttons, "Predict", self.on_predict, PRIMARY, PRIMARY_HOVER, PRIMARY_PRESS, "white",
                   (self.body_font, 14, "bold"), height=48).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 7))
        PillButton(buttons, "Load example", self.on_example, SECONDARY_BTN, SECONDARY_HOVER, SECONDARY_PRESS, TEXT,
                   (self.body_font, 12, "bold"), height=38).grid(row=1, column=0, sticky="ew", padx=(0, 5))
        PillButton(buttons, "Clear", self.on_clear, SECONDARY_BTN, SECONDARY_HOVER, SECONDARY_PRESS, TEXT,
                   (self.body_font, 12, "bold"), height=38).grid(row=1, column=1, sticky="ew", padx=(5, 0))

        self.badge = ResultBadge(card, (self.title_font, 19, "bold italic"), height=72)
        self.badge.grid(row=row + 1, column=0, columnspan=4, sticky="ew", pady=(0, 6))
        self.badge.set("No prediction yet", NEUTRAL_BADGE, MUTED)

        self.description = tk.Label(
            card, text="Fill in the form and press Predict.", bg=CARD, fg=MUTED,
            anchor="w", font=(self.body_font, 11),
        )
        self.description.grid(row=row + 2, column=0, columnspan=4, sticky="w", pady=(0, 8))

        tk.Label(card, text="Class probabilities", bg=CARD, fg=TEXT, anchor="w",
                 font=(self.body_font, 12, "bold")).grid(row=row + 3, column=0, columnspan=4, sticky="w", pady=(2, 2))
        self.bars = ProbabilityBars(card, self.body_font)
        self.bars.grid(row=row + 4, column=0, columnspan=4, sticky="ew")
        self.bars.render(None)

    # ---------------------------------------------------------- scrolling
    def _refresh_scroll(self):
        self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))
        content_h = self.scroll_canvas.bbox("all")[3] if self.scroll_canvas.bbox("all") else 0
        if content_h <= self.scroll_canvas.winfo_height() + 2:
            self.scrollbar.grid_remove()
            self.scroll_canvas.yview_moveto(0)
        else:
            self.scrollbar.grid()

    def _on_wheel(self, event):
        if self.scrollbar.winfo_ismapped():
            self.scroll_canvas.yview_scroll(int(-event.delta / 120), "units")

    # ---------------------------------------------------------- actions
    def on_predict(self):
        raw = {name: var.get() for name, var in self.vars.items()}
        self.status.config(text="●  Predicting...", fg=MUTED)
        self.update_idletasks()
        result = predict_from_form(raw)

        if not result["ok"]:
            self._reset_result()
            self.status.config(text="●  Please fix the input and try again.", fg=ERROR)
            messagebox.showerror("Cannot predict", "\n".join(result["errors"]))
            return

        label = result["label"]
        self.badge.set(CLASS_TITLES.get(label, label), CLASS_COLORS.get(label, PRIMARY), "white")
        self.description.config(text=result["description"], fg=TEXT)
        self.bars.render(result["probabilities"], best=label)
        self.status.config(text="●  Prediction complete", fg=SUCCESS)

    def on_example(self):
        for name, value in EXAMPLE.items():
            self.vars[name].set(value)
        self.status.config(text="●  Example patient loaded - press Predict.", fg=MUTED)

    def on_clear(self):
        for var in self.vars.values():
            var.set("")
        self._reset_result()
        self.status.config(text="●  Ready", fg=MUTED)

    def _reset_result(self):
        self.badge.set("No prediction yet", NEUTRAL_BADGE, MUTED)
        self.description.config(text="Fill in the form and press Predict.", fg=MUTED)
        self.bars.render(None)


if __name__ == "__main__":
    App().mainloop()