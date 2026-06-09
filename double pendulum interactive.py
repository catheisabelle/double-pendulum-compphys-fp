import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp
import os, sys, subprocess, shutil, tempfile

# Physics constants and parameters
G = 9.81
T_END = 30.0
DT    = 0.005

def make_derivs(m1, m2, L1, L2):
    def derivs(t, y):
        th1, w1, th2, w2 = y
        dth   = th1 - th2
        denom = 2*m1 + m2 - m2*np.cos(2*dth)
        dw1   = (
            -G*(2*m1 + m2)*np.sin(th1)
            - m2*G*np.sin(th1 - 2*th2)
            - 2*np.sin(dth)*m2*(w2**2*L2 + w1**2*L1*np.cos(dth))
        ) / (L1 * denom)
        dw2   = (
            2*np.sin(dth)*(
                w1**2*L1*(m1 + m2)
                + G*(m1 + m2)*np.cos(th1)
                + w2**2*L2*m2*np.cos(dth)
            )
        ) / (L2 * denom)
        return [w1, dw1, w2, dw2]
    return derivs


def simulate(m1, m2, L1, L2):
    t_eval = np.arange(0, T_END, DT)
    y0     = [np.radians(110), 0.0, np.radians(110), 0.0]
    sol    = solve_ivp(make_derivs(m1, m2, L1, L2),
                       (0, T_END), y0,
                       method="DOP853", t_eval=t_eval,
                       rtol=1e-10, atol=1e-12)
    th1, w1, th2, w2 = sol.y
    x1 =  L1 * np.sin(th1)
    y1 = -L1 * np.cos(th1)
    x2 =  x1 + L2 * np.sin(th2)
    y2 =  y1 - L2 * np.cos(th2)
    return t_eval, x1, y1, x2, y2


def build_animation(m1, m2, L1, L2, out_path, progress_cb=None):
    """Builds an animation and saves it to disk.

    If ffmpeg is available, an MP4 is written to `out_path`.
    If ffmpeg is not available, falls back to saving a GIF next to `out_path`
    and returns the actual path written.
    """
    t_eval, x1, y1, x2, y2 = simulate(m1, m2, L1, L2)

    LIMIT        = (L1 + L2) * 1.08   # tight but no clipping
    STEP         = 3
    TRAIL_LEN    = 400
    n_frames     = len(t_eval) // STEP
    FIG_PX       = 720
    DPI          = 100

    fig, ax = plt.subplots(figsize=(FIG_PX/DPI, FIG_PX/DPI),
                           dpi=DPI, facecolor="#0a0a14")
    ax.set_facecolor("#0a0a14")
    ax.set_xlim(-LIMIT, LIMIT)
    ax.set_ylim(-LIMIT, LIMIT)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)", color="white")
    ax.set_ylabel("Y (m)", color="white")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#333")
    ax.grid(True, color="#1a1a1a", linewidth=0.5)

    # Max-reach circle
    reach = plt.Circle((0, 0), L1+L2, color="#ffffff",
                        fill=False, lw=0.5, alpha=0.15, linestyle="--")
    ax.add_patch(reach)

    # Parameter annotation
    ax.text(0.98, 0.02,
            f"m₁={m1:.1f} kg  m₂={m2:.1f} kg\nL₁={L1:.1f} m  L₂={L2:.1f} m",
            transform=ax.transAxes, color="#aaaaaa", fontsize=9,
            ha="right", va="bottom", family="monospace")

    ax.plot(0, 0, "s", color="white", ms=8, zorder=10)
    title_obj  = ax.set_title("2D Double Pendulum", color="white", fontsize=13)
    time_text  = ax.text(0.02, 0.96, "", transform=ax.transAxes,
                         color="white", fontsize=11, va="top")

    trail1, = ax.plot([], [], color="#3355ff", lw=1.0, alpha=0.35)
    trail2, = ax.plot([], [], color="cyan",    lw=1.8, alpha=0.85)
    rod1,   = ax.plot([], [], color="#dddddd", lw=2.5, solid_capstyle="round")
    rod2,   = ax.plot([], [], color="#dddddd", lw=2.5, solid_capstyle="round")
    bob1,   = ax.plot([], [], "o", color="#4488ff", ms=12, zorder=9)
    bob2,   = ax.plot([], [], "o", color="#ff4422", ms=16, zorder=9)

    # Time text is a Text artist and doesn't implement set_data(), so keep it separate from the line artists we update with set_data().
    all_artists = [trail1, trail2, rod1, rod2, bob1, bob2]

    def init():
        for a in all_artists:
            a.set_data([], [])
        time_text.set_text("")
        return all_artists + [time_text]

    def update(frame):
        i  = min(frame * STEP, len(t_eval) - 1)
        ts = max(0, i - TRAIL_LEN)
        trail1.set_data(x1[ts:i+1], y1[ts:i+1])
        trail2.set_data(x2[ts:i+1], y2[ts:i+1])
        rod1.set_data([0, x1[i]],     [0, y1[i]])
        rod2.set_data([x1[i], x2[i]], [y1[i], y2[i]])
        bob1.set_data([x1[i]], [y1[i]])
        bob2.set_data([x2[i]], [y2[i]])
        time_text.set_text(f"t = {t_eval[i]:.2f} s")
        if progress_cb and frame % 100 == 0:
            progress_cb(int(frame / n_frames * 85))   # 0–85 % during render
        return all_artists + [time_text]

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames,
        init_func=init, interval=1000/60, blit=True)

    # Try ffmpeg first. If that fails, use imageio-ffmpeg if installed.
    ffmpeg_cmd = shutil.which("ffmpeg")
    if not ffmpeg_cmd:
        rcpath = matplotlib.rcParams.get("animation.ffmpeg_path")
        if rcpath:
            try:
                subprocess.run([rcpath, "-version"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, check=True)
                ffmpeg_cmd = rcpath
            except Exception:
                ffmpeg_cmd = None

    if not ffmpeg_cmd:
        try:
            import imageio_ffmpeg
            if hasattr(imageio_ffmpeg, "get_ffmpeg_exe"):
                ffmpeg_cmd = imageio_ffmpeg.get_ffmpeg_exe()
            elif hasattr(imageio_ffmpeg, "get_exe"):
                ffmpeg_cmd = imageio_ffmpeg.get_exe()
            else:
                ffmpeg_cmd = None
            if ffmpeg_cmd:
                matplotlib.rcParams["animation.ffmpeg_path"] = ffmpeg_cmd
        except Exception:
            ffmpeg_cmd = None

    if ffmpeg_cmd:
        try:
            subprocess.run([ffmpeg_cmd, "-version"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=True)
        except Exception:
            ffmpeg_cmd = None

    if ffmpeg_cmd:
        writer = animation.FFMpegWriter(fps=60, bitrate=4000,
                                        metadata=dict(title="2D Double Pendulum"))
        ani.save(out_path, writer=writer, dpi=DPI,
                 savefig_kwargs={"facecolor": "#0a0a14"})
        plt.close(fig)
        return out_path

    # Fallback: try to save as GIF using PillowWriter. If Pillow isn't available, raise a helpful error so the caller can surface it.
    gif_path = os.path.splitext(out_path)[0] + ".gif"
    try:
        from matplotlib.animation import PillowWriter
    except Exception:
        raise RuntimeError(
            "ffmpeg not found and PillowWriter is unavailable. Install ffmpeg "
            "(macOS: `brew install ffmpeg`) or install Pillow (`pip install pillow`).")

    # Create the GIF writer (lower frame rate for reasonable size)
    writer = PillowWriter(fps=30)
    ani.save(gif_path, writer=writer, dpi=DPI,
             savefig_kwargs={"facecolor": "#0a0a14"})
    plt.close(fig)
    return gif_path


# Preview image
def draw_preview(canvas, m1, m2, L1, L2):
    """Draw a quick static preview of the pendulum at rest position."""
    # Quick low-res simulation (3 s only)
    t_ev = np.arange(0, 3.0, 0.005)
    y0   = [np.radians(110), 0.0, np.radians(110), 0.0]
    sol  = solve_ivp(make_derivs(m1, m2, L1, L2),
                     (0, 3.0), y0,
                     method="DOP853", t_eval=t_ev,
                     rtol=1e-10, atol=1e-12)
    th1, _, th2, _ = sol.y
    x1 =  L1 * np.sin(th1)
    y1 = -L1 * np.cos(th1)
    x2 =  x1 + L2 * np.sin(th2)
    y2 =  y1 - L2 * np.cos(th2)

    LIMIT = (L1 + L2) * 1.1
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=90, facecolor="#0a0a14")
    ax.set_facecolor("#0a0a14")
    ax.set_xlim(-LIMIT, LIMIT); ax.set_ylim(-LIMIT, LIMIT)
    ax.set_aspect("equal")
    ax.axis("off")

    # Trajectory ghost
    ax.plot(x2, y2, color="cyan", lw=0.6, alpha=0.4)

    # Rods at t=0
    i = 0
    ax.plot([0, x1[i]], [0, y1[i]], color="#dddddd", lw=3, solid_capstyle="round")
    ax.plot([x1[i], x2[i]], [y1[i], y2[i]], color="#dddddd", lw=3, solid_capstyle="round")
    ax.plot(0, 0, "s", color="white", ms=7, zorder=10)
    ax.plot(x1[i], y1[i], "o", color="#4488ff", ms=10, zorder=9)
    ax.plot(x2[i], y2[i], "o", color="#ff4422", ms=14, zorder=9)

    reach = plt.Circle((0, 0), L1+L2, color="white",
                        fill=False, lw=0.4, alpha=0.12, linestyle="--")
    ax.add_patch(reach)

    tmp = os.path.join(tempfile.gettempdir(), "_dp_preview.png")
    fig.savefig(tmp, dpi=90, bbox_inches="tight", facecolor="#0a0a14")
    plt.close(fig)

    img = tk.PhotoImage(file=tmp)
    canvas.image = img          # keep reference
    canvas.config(image=img)


# GUI color scheme and fonts
BG      = "#11151f"
PANEL   = "#1b2233"
ACCENT  = "#73c6b6"
BTN     = "#3c5f73"
BTN_HOV = "#5d8ea5"
TEXT    = "#e5e8f1"
BTN_TEXT = "#f3f7fb"
SUBTLE  = "#9aa3b7"
RED     = "#ff6b6b"
GREEN   = "#70d7a7"

FONT_TITLE  = ("Courier New", 22, "bold")
FONT_LABEL  = ("Courier New", 11)
FONT_SMALL  = ("Courier New", 9)
FONT_BTN    = ("Courier New", 13, "bold")
FONT_VAL    = ("Courier New", 13, "bold")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Double Pendulum Demo Generator")
        self.configure(bg=BG)
        self.resizable(False, False)

        self._m1 = tk.DoubleVar(value=1.0)
        self._m2 = tk.DoubleVar(value=1.0)
        self._L1 = tk.DoubleVar(value=1.0)
        self._L2 = tk.DoubleVar(value=1.0)
        self._status = tk.StringVar(value="Ready.")
        self._progress = tk.IntVar(value=0)
        self._busy = False

        self._build_ui()
        self._refresh_preview()

    # Layout
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", padx=24, pady=(20, 0))
        tk.Label(hdr, text="⊛ DOUBLE PENDULUM", font=FONT_TITLE,
                 fg=ACCENT, bg=BG).pack(anchor="w")
        tk.Label(hdr, text="chaotic dynamics demo generator",
                 font=FONT_SMALL, fg=SUBTLE, bg=BG).pack(anchor="w")
        ttk.Separator(self, orient="horizontal").pack(fill="x",
                       padx=24, pady=10)

        # Body (controls + preview)
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", padx=24, pady=0)

        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="y", padx=(0, 16))
        right = tk.Frame(body, bg=PANEL, bd=0,
                         highlightthickness=1,
                         highlightbackground=ACCENT)
        right.pack(side="left", fill="both", expand=True)

        # Preview label inside panel
        tk.Label(right, text="PREVIEW", font=FONT_SMALL,
                 fg=SUBTLE, bg=PANEL).pack(pady=(6, 0))
        self._preview_lbl = tk.Label(right, bg=PANEL)
        self._preview_lbl.pack(padx=6, pady=(6, 2))
        tk.Label(right,
                 text="Preview shows the first 3 seconds of the animation",
                 font=FONT_SMALL, fg=TEXT, bg=PANEL, wraplength=260,
                 justify="center").pack(padx=8, pady=(0, 10))

        # Sliders and parameter labels
        tk.Label(left, text="PARAMETERS", font=FONT_SMALL,
                 fg=ACCENT, bg=BG).pack(anchor="w", pady=(0, 6))

        params = [
            ("Bob 1 Mass  m₁", self._m1, 1, 5, 0.1),
            ("Bob 2 Mass  m₂", self._m2, 1, 5, 0.1),
            ("Rod 1 Length L₁", self._L1, 1, 5, 0.1),
            ("Rod 2 Length L₂", self._L2, 1, 5, 0.1),
        ]
        self._val_labels = {}
        for label, var, lo, hi, res in params:
            row = tk.Frame(left, bg=BG)
            row.pack(fill="x", pady=4)

            tk.Label(row, text=label, font=FONT_LABEL,
                     fg=TEXT, bg=BG, width=20, anchor="w").pack(side="left")
            val_lbl = tk.Label(row, textvariable=var,
                               font=FONT_VAL, fg=ACCENT, bg=BG, width=5)
            val_lbl.pack(side="right")
            tk.Label(row, text="kg" if "Mass" in label else "m",
                     font=FONT_SMALL, fg=SUBTLE, bg=BG).pack(side="right")

            sl = tk.Scale(left, variable=var, from_=lo, to=hi,
                          resolution=res, orient="horizontal",
                          length=280, bg=BG, fg=TEXT,
                          troughcolor=PANEL, activebackground=ACCENT,
                          highlightthickness=0, bd=0,
                          showvalue=False,
                          command=lambda _v: self._on_slider())
            sl.pack(fill="x", pady=(0, 4))

            lim_row = tk.Frame(left, bg=BG)
            lim_row.pack(fill="x")
            tk.Label(lim_row, text=f"{lo}", font=FONT_SMALL,
                     fg=SUBTLE, bg=BG).pack(side="left")
            tk.Label(lim_row, text=f"{hi}", font=FONT_SMALL,
                     fg=SUBTLE, bg=BG).pack(side="right")

        # Generate button
        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=12)

        self._btn = tk.Button(
            left, text="▶  GENERATE DOUBLE PENDULUM DEMO",
            font=FONT_BTN, fg=BTN_TEXT, bg=BTN,
            activebackground=BTN_HOV, activeforeground=BTN_TEXT,
            relief="flat", bd=0, cursor="hand2", pady=12,
            command=self._start_generation)
        self._btn.pack(fill="x")

        # Progress bar 
        self._pbar = ttk.Progressbar(left, variable=self._progress,
                                     maximum=100, length=280)
        self._pbar.pack(fill="x", pady=(8, 0))

        # Status line
        self._status_lbl = tk.Label(left, textvariable=self._status,
                                    font=FONT_SMALL, fg=SUBTLE, bg=BG,
                                    wraplength=320, justify="left")
        self._status_lbl.pack(anchor="w", pady=(4, 0))

        # Footer 
        ttk.Separator(self, orient="horizontal").pack(fill="x",
                       padx=24, pady=10)
        tk.Label(self,
                 text="Mass & Length range: 1 – 5  |  Simulation: 30 s @ DOP853",
                 font=FONT_SMALL, fg=SUBTLE, bg=BG).pack(pady=(0, 12))

    # Callbacks
    def _on_slider(self):
        """Debounce: refresh preview 400 ms after last slider move."""
        if hasattr(self, "_preview_job"):
            self.after_cancel(self._preview_job)
        self._preview_job = self.after(400, self._refresh_preview)

    def _refresh_preview(self):
        m1 = round(self._m1.get(), 1)
        m2 = round(self._m2.get(), 1)
        L1 = round(self._L1.get(), 1)
        L2 = round(self._L2.get(), 1)
        draw_preview(self._preview_lbl, m1, m2, L1, L2)

    def _start_generation(self):
        if self._busy:
            return
        m1 = round(self._m1.get(), 1)
        m2 = round(self._m2.get(), 1)
        L1 = round(self._L1.get(), 1)
        L2 = round(self._L2.get(), 1)

        # Clamp just in case
        for v, lo, hi in [(m1, 1, 5), (m2, 1, 5), (L1, 1, 5), (L2, 1, 5)]:
            if not (lo <= v <= hi):
                messagebox.showerror("Invalid",
                    f"All values must be between 1 and 5. Got {v}.")
                return

        # Ask where to save
        out = filedialog.asksaveasfilename(
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4")],
            initialfile=f"double_pendulum_m{m1}_{m2}_L{L1}_{L2}.mp4",
            initialdir=os.path.expanduser("~/Desktop"),
            title="Save animation as…")
        if not out:
            return

        self._busy = True
        self._btn.config(state="disabled", text="⏳  Generating…")
        self._progress.set(0)
        self._status.set("Simulating physics (DOP853)…")
        self._status_lbl.config(fg=ACCENT)

        def worker():
            try:
                self.after(0, lambda: self._progress.set(5))
                self.after(0, lambda: self._status.set(
                    "Solving ODEs… (this takes ~2–4 min)"))

                def prog_cb(pct):
                    self.after(0, lambda: self._progress.set(pct))
                    self.after(0, lambda: self._status.set(
                        f"Rendering frames… {pct}%"))

                result_path = build_animation(m1, m2, L1, L2, out, progress_cb=prog_cb)

                self.after(0, lambda: self._progress.set(100))
                self.after(0, lambda: self._status.set(
                    f"✓ Saved: {os.path.basename(result_path)}"))
                self.after(0, lambda: self._status_lbl.config(fg=GREEN))
                self.after(0, lambda: messagebox.showinfo(
                    "Done!",
                    f"Animation saved to:\n{result_path}\n\n"
                    f"Parameters: m₁={m1} kg, m₂={m2} kg, "
                    f"L₁={L1} m, L₂={L2} m"))
            except Exception as e:
                self.after(0, lambda: self._status.set(f"Error: {e}"))
                self.after(0, lambda: self._status_lbl.config(fg=RED))
                self.after(0, lambda: messagebox.showerror("Error", str(e)))
            finally:
                self.after(0, self._reset_btn)

        threading.Thread(target=worker, daemon=True).start()

    def _reset_btn(self):
        self._busy = False
        self._btn.config(state="normal",
                         text="▶  GENERATE DOUBLE PENDULUM DEMO")
        

# Entry point
if __name__ == "__main__":
    app = App()
    app.mainloop()
    
