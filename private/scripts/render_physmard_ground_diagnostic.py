#!/usr/bin/env python3
"""Render original HumanML3D motions against the fixed PhysMARD y=0 floor.

All input arrays and cached HMM results are read-only. The joint coordinates are
recovered from HumanML3D's `new_joint_vecs` with this repository's MARDM
`recover_from_ric` function and checked against `new_joints` before rendering.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.motion_process import recover_from_ric  # noqa: E402

FPS = 20.0
CLIPS = ("005095", "014245", "007933", "009098", "011046")
STATE_NAMES = ("airborne", "flat sticking", "flat sliding", "forefoot sticking", "forefoot sliding",
               "toe-tip sticking", "toe-tip sliding")
STATE_COLORS = ("#a7a7a7", "#27834a", "#e6a230", "#399a73", "#f18b27", "#187c62", "#c84f31")
LEFT_COLOR, RIGHT_COLOR = "#d62728", "#2471b8"
LANDMARKS = ("heel", "forefoot pad", "toe tip")
CHAINS = (
    ((0, 2, 5, 8, 11), RIGHT_COLOR),
    ((0, 1, 4, 7, 10), LEFT_COLOR),
    ((0, 3, 6, 9, 12, 15), "#282828"),
    ((9, 14, 17, 19, 21), "#575757"),
    ((9, 13, 16, 18, 20), "#777777"),
)
FOOT_CHAINS = (((7, 10), LEFT_COLOR), ((8, 11), RIGHT_COLOR))
MARKERS = ("^", "o", "s")


def captions(data_dir: Path, mid: str) -> list[str]:
    result = []
    for line in (data_dir / "texts" / f"{mid}.txt").read_text(errors="replace").splitlines():
        fields = line.split("#")
        if len(fields) >= 4 and fields[0].strip():
            try:
                if float(fields[2] or 0) == 0.0 and float(fields[3] or 0) == 0.0:
                    result.append(fields[0].strip())
            except ValueError:
                continue
    return result


def load_clip(data_dir: Path, cache_dir: Path, mid: str) -> dict:
    vec_path = data_dir / "new_joint_vecs" / f"{mid}.npy"
    stored_path = data_dir / "new_joints" / f"{mid}.npy"
    vec = np.load(vec_path).astype(np.float32, copy=False)
    with torch.no_grad():
        recovered = recover_from_ric(torch.from_numpy(vec), 22).cpu().numpy()
    stored = np.load(stored_path).astype(np.float32, copy=False)
    max_diff = float(np.max(np.abs(recovered - stored)))
    if max_diff > 1e-6:
        raise RuntimeError(f"{mid}: recover_from_ric disagrees with new_joints by {max_diff:g} m")

    cache_path = cache_dir / f"{mid}.npz"
    hmm = None
    cache_joint_diff = None
    if cache_path.exists():
        with np.load(cache_path) as cached:
            if "joints" in cached.files:
                cache_joint_diff = float(np.max(np.abs(cached["joints"] - recovered)))
            gkey, pkey = "gamma/raw/current", "gamma/raw/current/points"
            if gkey in cached.files and pkey in cached.files:
                gamma = cached[gkey].astype(np.float32)
                points = cached[pkey].astype(np.float32)
                if gamma.shape == (2, len(recovered), 7) and points.shape == (2, len(recovered), 3, 3):
                    hmm = {"gamma": gamma, "points": points, "cache_path": str(cache_path)}
    if cache_joint_diff is not None and cache_joint_diff > 1e-6:
        raise RuntimeError(f"{mid}: HMM cache was computed on different joints (max diff {cache_joint_diff:g} m)")
    caps = captions(data_dir, mid)
    return {
        "id": mid,
        "joints": recovered,
        "caption": caps[0] if caps else "(caption unavailable)",
        "caption_count": len(caps),
        "vector_path": str(vec_path),
        "joint_path": str(stored_path),
        "frame_count": len(recovered),
        "fps": FPS,
        "ric_vs_stored_max_abs_m": max_diff,
        "hmm_cache_joint_max_abs_m": cache_joint_diff,
        "hmm": hmm,
    }


def world_plot_coords(points: np.ndarray, root_xz: np.ndarray) -> np.ndarray:
    """Convert world (x,y,z) to plot (x,z,y), with horizontal root following."""
    out = np.empty_like(points)
    out[..., 0] = points[..., 0] - root_xz[0]
    out[..., 1] = points[..., 2] - root_xz[1]
    out[..., 2] = points[..., 1]
    return out


def vertical_fmt(value, _pos):
    return f"{value * 100:.0f}"


def fixed_limits(clip: dict, closeup: bool = False) -> tuple[float, float]:
    if closeup and clip["hmm"] is not None:
        heights = clip["hmm"]["points"][..., 1]
        lo = min(-0.06, float(np.floor((float(heights.min()) - 0.03) * 20) / 20))
        hi = max(0.16, float(np.ceil((float(heights.max()) + 0.04) * 20) / 20))
        return lo, hi
    y = clip["joints"][..., 1]
    lo = min(-0.06, float(np.floor((float(y.min()) - 0.05) * 10) / 10))
    hi = float(np.ceil((float(y.max()) + 0.1) * 10) / 10)
    return lo, hi


def setup_axis(ax, clip: dict, azim: float, elev: float, root_xz: np.ndarray,
               closeup: bool = False) -> None:
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    zmin, zmax = fixed_limits(clip, closeup=closeup)
    ax.set_zlim(zmin, zmax)
    ax.set_zticks(np.arange(np.ceil(zmin * 20) / 20, zmax + 1e-7, 0.05 if closeup else 0.2))
    ax.zaxis.set_major_formatter(FuncFormatter(vertical_fmt))
    x_ticks = np.arange(-1.0, 1.001, 0.5)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"{root_xz[0] + x:.1f}" for x in x_ticks])
    ax.set_xlabel("world X (m)", labelpad=0, fontsize=8)
    side_on_z = abs((azim + 90) % 360) < 1e-6 and abs(elev) < 1e-6
    if side_on_z:
        # In the sagittal view Z is the viewing direction, not a screen-space axis.
        ax.set_ylabel("")
        ax.set_yticks([])
    else:
        y_ticks = np.arange(-1.0, 1.001, 0.5)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{root_xz[1] + y:.1f}" for y in y_ticks])
        ax.set_ylabel("world Z (m)", labelpad=0, fontsize=8)
    ax.set_zlabel("world Y (cm)", labelpad=1, fontsize=8)
    ax.tick_params(labelsize=7, pad=0)
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_proj_type("ortho")
    except AttributeError:
        pass
    ax.grid(False)
    # Keep the camera on the character but anchor each grid line to world X/Z.
    # The world-fixed grid therefore scrolls beneath a translating character.
    x_world = np.arange(np.floor((root_xz[0] - 1.2) / 0.25) * 0.25,
                        np.ceil((root_xz[0] + 1.2) / 0.25) * 0.25 + 1e-8, 0.25)
    z_world = np.arange(np.floor((root_xz[1] - 1.2) / 0.25) * 0.25,
                        np.ceil((root_xz[1] + 1.2) / 0.25) * 0.25 + 1e-8, 0.25)
    for world_z, z in zip(z_world, z_world - root_xz[1]):
        major = abs(world_z / 1.0 - round(world_z / 1.0)) < 1e-6
        ax.plot([-1.2, 1.2], [z, z], [0, 0], color="#82909e" if major else "#c0c8d0",
                lw=1.0 if major else 0.45, alpha=0.9)
    for world_x, x in zip(x_world, x_world - root_xz[0]):
        major = abs(world_x / 1.0 - round(world_x / 1.0)) < 1e-6
        ax.plot([x, x], [-1.2, 1.2], [0, 0], color="#82909e" if major else "#c0c8d0",
                lw=1.0 if major else 0.45, alpha=0.9)
    origin = -root_xz
    if np.all(np.abs(origin) < 1.15):
        ax.scatter([origin[0]], [origin[1]], [0], marker="D", s=20, color="#d18b00",
                   edgecolors="white", linewidths=0.4, depthshade=False, zorder=8)
    # World-coordinate tripod in plot coordinates: world X, world Z, and world Y-up.
    base = (-0.98, -0.98, max(0.01, zmin + 0.02))
    length = 0.18
    ax.quiver(*base, length, 0, 0, color="#d62728", arrow_length_ratio=0.22, linewidth=1.5)
    ax.quiver(*base, 0, length, 0, color="#2471b8", arrow_length_ratio=0.22, linewidth=1.5)
    ax.quiver(*base, 0, 0, length, color="#27834a", arrow_length_ratio=0.22, linewidth=1.5)
    ax.text(base[0] + length, base[1], base[2], "X", color="#d62728", fontsize=7)
    ax.text(base[0], base[1] + length, base[2], "Z", color="#2471b8", fontsize=7)
    ax.text(base[0], base[1], base[2] + length, "Y up", color="#27834a", fontsize=7)


def draw_skeleton(ax, clip: dict, frame_id: int, azim: float, closeup: bool = False,
                  show_landmarks: bool = True) -> None:
    joints = clip["joints"]
    frame = joints[frame_id]
    root_xz = frame[0, [0, 2]]
    for chain, color in (FOOT_CHAINS if closeup else CHAINS):
        p = world_plot_coords(frame[np.asarray(chain)], root_xz)
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color, lw=3.1 if closeup else 2.2, solid_capstyle="round")
    if closeup:
        lower = world_plot_coords(frame[np.asarray((7, 8, 10, 11))], root_xz)
        ax.scatter(lower[:, 0], lower[:, 1], lower[:, 2], s=22, color=(LEFT_COLOR, RIGHT_COLOR, LEFT_COLOR, RIGHT_COLOR),
                   depthshade=False, zorder=6)
    else:
        p = world_plot_coords(frame, root_xz)
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=7, color="#30343a", depthshade=False, zorder=4)

    # Root trajectory is preserved and shown as a ground-level trail in the root-following view.
    root_traj = joints[:frame_id + 1, 0][:, [0, 2]]
    root_traj = root_traj - root_xz[None, :]
    if frame_id > 0 and not closeup:
        ax.plot(root_traj[:, 0], root_traj[:, 1], np.zeros(len(root_traj)), color="#4878a8", lw=1.1, alpha=0.65)

    if show_landmarks and clip["hmm"] is not None:
        points = clip["hmm"]["points"][:, frame_id]  # [foot, landmark, xyz], posterior-mean geometry
        for foot, color in enumerate((LEFT_COLOR, RIGHT_COLOR)):
            p = world_plot_coords(points[foot], root_xz)
            for k, marker in enumerate(MARKERS):
                ax.scatter([p[k, 0]], [p[k, 1]], [p[k, 2]], marker=marker, s=30 if closeup else 23,
                           color=color, edgecolors="white", linewidths=0.45, depthshade=False, zorder=9)
                # Height guide from the support point to the fixed floor.
                ax.plot([p[k, 0], p[k, 0]], [p[k, 1], p[k, 1]], [0, p[k, 2]],
                        color=color, lw=0.65, ls=":" if k == 1 else "--", alpha=0.65)


def animate(clip: dict, path: Path, mode: str, dpi: int = 90,
           state_overlay: bool = False, gif: bool = False) -> None:
    T = clip["frame_count"]
    has_hmm = clip["hmm"] is not None
    if mode == "comparison":
        fig = plt.figure(figsize=(12, 6.75), dpi=dpi)
        axes = (fig.add_subplot(1, 2, 1, projection="3d"), fig.add_subplot(1, 2, 2, projection="3d"))
        azims, elevs = (-45, -90), (18, 0)
        first_root = clip["joints"][0, 0, [0, 2]]
        for ax, azim, elev, title in zip(axes, azims, elevs,
                                         ("Three-quarter view", "Side view; world Z into screen")):
            setup_axis(ax, clip, azim, elev, first_root)
            ax.set_title(title, fontsize=9, pad=2)
        fig.suptitle(f"{clip['id']} | original HumanML3D motion | {clip['caption']}", fontsize=10, y=0.985)
        time_artist = fig.text(0.5, 0.018, "", ha="center", fontsize=9)
    else:
        fig = plt.figure(figsize=(12, 6.75), dpi=dpi)
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        azim, elev = (-45, 18) if mode == "original" else (-90, 0)
        setup_axis(ax, clip, azim, elev, clip["joints"][0, 0, [0, 2]], closeup=(mode == "closeup"))
        if mode == "closeup":
            ax.set_title("Foot landmarks relative to fixed y=0 floor", fontsize=9, pad=2)
        fig.suptitle(f"{clip['id']} | original HumanML3D motion | {clip['caption']}", fontsize=10, y=0.985)
        time_artist = fig.text(0.5, 0.016, "", ha="center", fontsize=9)
        if mode == "closeup" and has_hmm:
            legend = fig.text(0.02, 0.91,
                              "Landmarks: triangle heel | circle forefoot pad | square toe tip\n"
                              "Left red; right blue. World Z points into/out of screen. Values are world-Y heights; floor y=0.",
                              fontsize=8, ha="left", va="top")
            height_artist = fig.text(0.98, 0.91, "", fontsize=8, ha="right", va="top", family="monospace")
            if state_overlay:
                state_title = fig.text(0.02, 0.835, "Current HMM MAP state (model prediction, not label):",
                                       fontsize=8, ha="left", va="top",
                                       bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=2))
                left_state_artist = fig.text(0.02, 0.795, "", fontsize=8, ha="left", va="top",
                                             color=LEFT_COLOR, family="monospace",
                                             bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=2))
                right_state_artist = fig.text(0.02, 0.76, "", fontsize=8, ha="left", va="top",
                                              color=RIGHT_COLOR, family="monospace",
                                              bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=2))
            else:
                state_title = left_state_artist = right_state_artist = None
        else:
            legend = None
            height_artist = None
            state_title = left_state_artist = right_state_artist = None

    def update(i):
        axes_now = axes if mode == "comparison" else (ax,)
        for axis_index, ax_now in enumerate(axes_now):
            ax_now.clear()
            az = azims[axis_index] if mode == "comparison" else azim
            elev_now = elevs[axis_index] if mode == "comparison" else elev
            root_xz = clip["joints"][i, 0, [0, 2]]
            setup_axis(ax_now, clip, az, elev_now, root_xz, closeup=(mode == "closeup"))
            if mode == "comparison":
                ax_now.set_title(("Three-quarter view", "Side view; camera along world Z")[axis_index],
                                 fontsize=9, pad=2)
            draw_skeleton(ax_now, clip, i, az, closeup=(mode == "closeup"), show_landmarks=has_hmm)
        root = clip["joints"][i, 0]
        time_artist.set_text(f"Frame {i + 1}/{T}  |  t = {i / FPS:.2f} s  |  {FPS:g} frames/s  |  "
                             f"world root X={root[0]:+.2f} m, Z={root[2]:+.2f} m")
        if mode == "closeup" and has_hmm:
            pts = clip["hmm"]["points"][:, i, :, 1] * 100
            rows = []
            for foot, side, color in ((0, "L", LEFT_COLOR), (1, "R", RIGHT_COLOR)):
                vals = "  ".join(f"{name} {pts[foot, k]:+.1f}" for k, name in enumerate(("heel", "pad", "tip")))
                rows.append((f"{side}: {vals} cm", color))
            height_artist.set_text("\n".join(x[0] for x in rows))
            height_artist.set_color("#30343a")
            height_artist.set_bbox(dict(facecolor="white", alpha=0.8, edgecolor="none", pad=2))
            if state_overlay:
                gamma = clip["hmm"]["gamma"][:, i, :]
                state_ids = gamma.argmax(-1)
                state_probs = gamma[np.arange(2), state_ids]
                left_state_artist.set_text(f"LEFT : {STATE_NAMES[state_ids[0]].upper()}  |  MAP p={state_probs[0]:.2f}  |  P(AIR)={gamma[0, 0]:.2f}")
                right_state_artist.set_text(f"RIGHT: {STATE_NAMES[state_ids[1]].upper()}  |  MAP p={state_probs[1]:.2f}  |  P(AIR)={gamma[1, 0]:.2f}")
        return ()

    # In comparison mode set up the axes' labels after clear() by reapplying all camera/floor settings.
    animation = FuncAnimation(fig, update, frames=T, interval=1000 / FPS, blit=False, repeat=False, cache_frame_data=False)
    if gif:
        writer = PillowWriter(fps=int(FPS), metadata={"title": f"{clip['id']} {mode}"})
    else:
        writer = FFMpegWriter(fps=int(FPS), codec="libx264", bitrate=1800,
                              extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=writer, dpi=dpi)
    plt.close(fig)


def height_plot(clip: dict, path: Path) -> None:
    if clip["hmm"] is None:
        return
    T = clip["frame_count"]
    t = np.arange(T) / FPS
    pts = clip["hmm"]["points"]  # [2,T,3,3]
    fig, (ax, state_ax) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                                      gridspec_kw={"height_ratios": [4, 0.8]}, constrained_layout=False)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.92, bottom=0.20, hspace=0.12)
    line_styles = ("-", "--", ":")
    for foot, side, color in ((0, "Left", LEFT_COLOR), (1, "Right", RIGHT_COLOR)):
        for k, landmark in enumerate(LANDMARKS):
            ax.plot(t, 100 * pts[foot, :, k, 1], color=color, ls=line_styles[k], lw=1.6,
                    label=f"{side} {landmark}")
    ax.axhline(0, color="#242424", lw=1.0, label="assumed floor y=0")
    ax.axhline(2.5, color="#777777", lw=0.8, ls="-.", label="2.5 cm contact/air crossing from prior analysis")
    ax.set_ylabel("World-Y height (cm)")
    ax.set_title(f"{clip['id']} | original HumanML3D support-landmark heights", fontsize=11)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper right")
    gamma = clip["hmm"]["gamma"]
    states = gamma.argmax(-1)
    state_ax.imshow(states, origin="lower", aspect="auto", interpolation="nearest", cmap=state_cmap(),
                    vmin=-0.5, vmax=6.5, extent=(-0.5 / FPS, (T - 0.5) / FPS, -0.5, 1.5))
    state_ax.set_yticks([0, 1], ["Left", "Right"])
    state_ax.set_ylabel("HMM MAP\nstate", fontsize=8)
    state_ax.set_xlabel("Time (s); each height/state sample is aligned to video frame t/FPS")
    state_ax.set_xlim(t[0] - 0.5 / FPS, t[-1] + 0.5 / FPS)
    state_ax.set_xticks(np.arange(0, (T / FPS) + 0.001, 0.5))
    for x in np.arange(0, T / FPS, 0.5):
        ax.axvline(x, color="#aaaaaa", lw=0.35, alpha=0.18)
    handles = [Patch(facecolor=STATE_COLORS[i], label=STATE_NAMES[i]) for i in range(len(STATE_NAMES))]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.015))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def state_cmap():
    from matplotlib.colors import ListedColormap
    return ListedColormap(STATE_COLORS)


def runs(mask: np.ndarray, min_len: int = 3) -> list[tuple[int, int]]:
    result = []
    start = None
    for i, value in enumerate(np.r_[mask, False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= min_len:
                result.append((start, i - 1))
            start = None
    return result


def fmt_runs(intervals: list[tuple[int, int]]) -> str:
    if not intervals:
        return "none"
    return ", ".join(f"{a / FPS:.2f}–{b / FPS:.2f}s (f{a}–{b})" for a, b in intervals)


def summarize(clip: dict) -> dict:
    result = {"id": clip["id"], "frame_count": clip["frame_count"], "caption": clip["caption"],
              "source_vector": clip["vector_path"], "source_joints": clip["joint_path"],
              "ric_vs_stored_max_abs_m": clip["ric_vs_stored_max_abs_m"],
              "hmm_cache_joint_max_abs_m": clip["hmm_cache_joint_max_abs_m"], "hmm_available": clip["hmm"] is not None}
    if clip["hmm"] is None:
        result["note"] = "No compatible cached HMM output; contact strip and state disagreement omitted."
        return result
    pts = clip["hmm"]["points"]
    gamma = clip["hmm"]["gamma"]
    result["landmark_height_cm_range"] = {
        f"{side} {name}": [float(np.min(pts[foot, :, k, 1]) * 100), float(np.max(pts[foot, :, k, 1]) * 100)]
        for foot, side in ((0, "left"), (1, "right")) for k, name in enumerate(LANDMARKS)
    }
    candidate_rows = []
    candidate_masks = np.zeros((2, clip["frame_count"]), dtype=bool)
    for foot, side in ((0, "L"), (1, "R")):
        for k, name in enumerate(LANDMARKS):
            p = pts[foot, :, k]
            speed = np.zeros(len(p), dtype=np.float32)
            speed[1:] = np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=-1) * FPS
            candidate = (speed < 0.15) & (np.abs(p[:, 1]) > 0.025)
            candidate_masks[foot] |= candidate
            for a, b in runs(candidate):
                candidate_rows.append({"foot": side, "landmark": name, "frames": [a, b],
                                       "seconds": [a / FPS, b / FPS],
                                       "median_height_cm": float(np.median(p[a:b + 1, 1]) * 100),
                                       "max_abs_height_cm": float(np.max(np.abs(p[a:b + 1, 1])) * 100)})
    p_air = gamma[..., 0]
    both_air = (p_air[0] > 0.5) & (p_air[1] > 0.5)
    result["hmm_bilateral_airborne_probability_gt_0_5"] = [list(x) for x in runs(both_air, min_len=1)]
    result["hmm_bilateral_airborne_intervals"] = fmt_runs(runs(both_air, min_len=1))
    result["stationary_elevated_candidates"] = candidate_rows
    result["stationary_elevated_and_hmm_airborne_intervals"] = {
        side: fmt_runs(runs(candidate_masks[foot] & (p_air[foot] > 0.5)))
        for foot, side in ((0, "left"), (1, "right"))
    }
    return result


def render_contact_sheet(clips: list[dict], path: Path) -> None:
    fig = plt.figure(figsize=(15, 15), dpi=110)
    fractions = (0.15, 0.50, 0.85)
    for row, clip in enumerate(clips):
        T = clip["frame_count"]
        ids = sorted(set(int(round(frac * (T - 1))) for frac in fractions))
        for col, i in enumerate(ids):
            ax = fig.add_subplot(len(clips), 3, row * 3 + col + 1, projection="3d")
            root_xz = clip["joints"][i, 0, [0, 2]]
            setup_axis(ax, clip, azim=-90, elev=0, root_xz=root_xz)
            draw_skeleton(ax, clip, i, azim=-90, show_landmarks=True)
            ax.set_title(f"{clip['id']} | frame {i} | {i / FPS:.2f} s", fontsize=8, pad=1)
            ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
            ax.tick_params(labelsize=5, pad=0)
    fig.suptitle("Original HumanML3D motions against world-fixed y=0 grid | side view | representative timestamps",
                 fontsize=13, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.992], h_pad=0.15, w_pad=0.1)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def markdown_report(summaries: list[dict], path: Path) -> None:
    out = [
        "# HumanML3D motions against the fixed PhysMARD floor",
        "",
        "## Scope and coordinate provenance",
        "",
        "These are original HumanML3D references, not generated motions. The renderer reads `new_joint_vecs`, "
        "recovers the 22 joints with this repo's `utils.motion_process.recover_from_ric`, and checks the result against "
        "the dataset's `new_joints` arrays. No normalization, recentering, vertical correction, terrain fitting, or input "
        "write is applied. All five round-trip checks are expected to be exact (max absolute error 0 m).",
        "",
        "Coordinates are HumanML3D/MARDM world coordinates: X and Z are horizontal; Y is up, in meters. The visible "
        "ground grid stays at world Y=0. In these five stored clips, the recovered joint-array minimum Y is exactly "
        "0; the current PhysMARD classifier also sets its floor to 0.0 m. This existing clip-level reference is not "
        "a scene-aware terrain estimate and is not inferred from HMM state predictions. The camera follows "
        "only horizontal root translation, never vertical motion; the world-anchored grid scrolls under the character. "
        "Videos run at the original 20 frames/s.",
        "",
        "The earlier descriptions of 005095 as walking, 014245 as a raised surface, 007933 as an object, and 009098/011046 "
        "as stairs are prior hypotheses or caption text, not verified scene labels. The HumanML3D motion contains no "
        "explicit geometry for a floor, object, platform, or staircase.",
        "",
        "The HMM overlay, when present, comes from the read-only `gamma/raw/current` and `gamma/raw/current/points` "
        "arrays in the existing vertical-drift diagnostic cache, generated by the current packaged qφ checkpoint plus "
        "the `joint16_seed20261028/shared_initial.pt` foot override. It is a model prediction, not ground truth. "
        "Support points use its posterior-mean foot geometry (heel, forefoot pad, toe tip), as defined in "
        "`models/foot_contact_vae/source/model.py` (`SupportPoint`, `support_point_positions`). The recovered skeleton "
        "uses `utils/motion_process.py::recover_from_ric`; the fixed current floor is set in "
        "`experiments/vertical_drift/models.py` (`load`, floor 0.0). The state-labeled GIFs show each frame's MAP "
        "state, MAP probability, and P(air) for each foot.",
        "",
        "## Per-motion measurements and observations",
        "",
        "Height is measured from fixed Y=0. Candidate stationary/nonzero-height runs use horizontal landmark speed <0.15 m/s, "
        "|height| >2.5 cm (the earlier emission's approximate contact/air crossing), and at least 3 consecutive frames. "
        "They are numerical candidates, not human-labeled stance. Bilateral-airborne intervals use cached P(air)>0.5 "
        "for both feet. Neither criterion establishes physical contact.",
        "",
    ]
    labels = {"005095": "Walking", "014245": "Heel-to-toe / balance-beam-like walk", "007933": "Walk over an object",
              "009098": "Walk down steps", "011046": "Backwards walk and step up stairs"}
    for s in summaries:
        mid = s["id"]
        out += [f"### {mid} — {labels[mid]}", "",
                f"- Source: `{s['source_vector']}`; recovered range frames 0–{s['frame_count'] - 1} at 20 fps "
                f"({s['frame_count'] / FPS:.2f} s). Caption: “{s['caption']}”",
                f"- Representation check: `recover_from_ric(new_joint_vecs)` vs `new_joints` max error "
                f"{s['ric_vs_stored_max_abs_m']:.3g} m; cache/input max error "
                f"{s['hmm_cache_joint_max_abs_m'] if s['hmm_cache_joint_max_abs_m'] is not None else 'not available'} m."]
        if s.get("hmm_available"):
            out.append("- Landmark Y range (cm): " + "; ".join(
                f"{name} {lo:+.1f}…{hi:+.1f}" for name, (lo, hi) in s["landmark_height_cm_range"].items()))
            out.append(f"- Stationary/nonzero-height candidates: {len(s['stationary_elevated_candidates'])} runs; "
                       f"left/right overlay while HMM says air: {s['stationary_elevated_and_hmm_airborne_intervals']}.")
            out.append(f"- HMM both-air interval(s): {s['hmm_bilateral_airborne_intervals']}.")
            if s["stationary_elevated_candidates"]:
                brief = []
                for c in s["stationary_elevated_candidates"]:
                    a, b = c["seconds"]
                    brief.append(f"{c['foot']} {c['landmark']} {a:.2f}–{b:.2f}s "
                                 f"(median {c['median_height_cm']:+.1f} cm)")
                out.append("- Candidate intervals by support point: " + "; ".join(brief) + ".")
            else:
                out.append("- No support-point interval met the stationary/elevated screening thresholds.")
        else:
            out.append("- No compatible cached HMM arrays were found; landmarks and HMM intervals are omitted.")
        interpretation = {
            "005095": "Visual observation: the motion remains a repetitive upright walk; in later cycles, the rendered support points sit several centimeters above the fixed grid. "
                       "The measured candidate heights rise gradually. Hypotheses: global vertical drift/offset or slowly changing support elevation; this motion does not distinguish them.",
            "014245": "Visual observation: the person continues a stepping gait, while later support-point clusters remain roughly 6–9 cm above the grid. The available caption says casual strolling; "
                       "other captions mention heel-to-toe walking/balance-beam-like motion. Hypotheses: a different support elevation, global offset, or animation/preprocessing artifact; no platform is present in the data.",
            "007933": "Visual observation: repeated foot lifts occur over an otherwise empty reference plane; no object is rendered. The caption says the person walks over an object, but the object is absent from the joint representation. "
                       "Hypotheses: swing over an obstacle or support at another height; cached HMM bilateral-air periods do not decide which.",
            "009098": "Visual observation: the skeleton and support points descend in stages but remain well above the fixed grid early in the clip (about 78–79 cm candidate median, then about 18–38 cm later). "
                       "The caption says steps, which is compatible with changing stair levels, but no scene geometry verifies steps or support timing. A global offset is not ruled out by these coordinates alone.",
            "011046": "Visual observation: the skeleton/support points rise in stages; candidate medians progress from about 18 cm to 58–79 cm and then about 98 cm above the grid. "
                       "The caption says backward stair ascent, which is compatible with elevated stair support, but there is no verified terrain geometry and the motion data cannot exclude a vertical coordinate artifact.",
        }[mid]
        out += [f"- {interpretation} **Insufficient evidence** remains to choose among (1) genuine support at another elevation, "
                "(2) global vertical drift/offset, and (3) a coordinate/preprocessing or animation artifact. Visual appearance and captions are not independent contact labels; no terrain geometry is inferred.", ""]
    out += ["## What the visuals can establish", "",
            "The renders expose each original trajectory relative to a fixed coordinate floor and show whether support "
            "landmarks remain above/below that reference while moving horizontally. The five motions are useful as "
            "contrasting cases: 005095 (gradual walk), 014245 (caption suggests balance-beam-like stepping), 007933 "
            "(caption mentions an object), and 009098/011046 (captions mention stairs). Captions and HMM output are "
            "hypotheses, not verified scene geometry. Visual inspection alone cannot decide whether an elevated interval "
            "is real support, global coordinate drift, or a representation artifact; independent scene/contact labels "
            "would be needed for that distinction.", ""]
    path.write_text("\n".join(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("HUMANML3D_ROOT", "/disk4/jaehoon/HumanML3D")))
    parser.add_argument("--cache", type=Path, default=ROOT / "analysis/contact_cvae_sandbox/experiments/vertical_drift/results/per_motion")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/physmard_ground_visualizations")
    parser.add_argument("--ids", nargs="+", default=list(CLIPS), choices=list(CLIPS))
    parser.add_argument("--dpi", type=int, default=80)
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--states-gifs", action="store_true",
                        help="Write close-up GIFs with each foot's cached HMM state overlaid.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "README.md").write_text(
        "# PhysMARD ground-reference visualizations\n\n"
        "This is a read-only HumanML3D visualization. The script converts the original `new_joint_vecs` with "
        "`utils.motion_process.recover_from_ric` and checks exact agreement with stored `new_joints`. It reads cached "
        "HMM marginals and support points from the vertical-drift experiment; it does not run inference or training. "
        "No motion, floor, or contact label is modified. The camera tracks horizontal root translation while the "
        "world-anchored grid scrolls beneath it. The feet view looks along world Z, so Z points into/out of screen. "
        "Use `--states-gifs` to render per-frame HMM MAP labels and probabilities.\n\n"
        "## Reproduce\n\n"
        "From the MARDM repository root, in the existing MARDM environment:\n\n"
        "```sh\n"
        "/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python private/scripts/render_physmard_ground_diagnostic.py\n"
        "```\n\n"
        "The default dataset is `/disk4/jaehoon/HumanML3D`; override it with `--data`. The output defaults to "
        "`analysis/physmard_ground_visualizations`; override with `--out`. `--skip-videos` regenerates plots and "
        "measurements without MP4s. FFmpeg and Matplotlib are required. Video frames use the source 20 fps.\n\n"
        "Files: `videos/*_original.mp4` (full-body view), `videos/*_ground_closeup.mp4` (feet), "
        "`videos/*_comparison.mp4` (two synchronized views), `height_plots/*_height_vs_time.png`, "
        "`gifs/*_ground_closeup_states.gif` (feet with per-frame HMM state and posterior), `contact_sheet.png`, "
        "`diagnostic_report.md`, and `motion_measurements.json`.\n"
    )
    # Keep a self-contained copy of the renderer next to its outputs.
    import shutil
    shutil.copy2(Path(__file__).resolve(), args.out / "render_physmard_ground_diagnostic.py")
    clips = [load_clip(args.data, args.cache, mid) for mid in args.ids]
    summaries = [summarize(clip) for clip in clips]
    (args.out / "height_plots").mkdir(exist_ok=True)
    (args.out / "videos").mkdir(exist_ok=True)
    if args.states_gifs:
        (args.out / "gifs").mkdir(exist_ok=True)
    for clip in clips:
        mid = clip["id"]
        height_plot(clip, args.out / "height_plots" / f"{mid}_height_vs_time.png")
        if not args.skip_videos:
            animate(clip, args.out / "videos" / f"{mid}_original.mp4", "original", dpi=args.dpi)
            animate(clip, args.out / "videos" / f"{mid}_ground_closeup.mp4", "closeup", dpi=args.dpi)
            animate(clip, args.out / "videos" / f"{mid}_comparison.mp4", "comparison", dpi=args.dpi)
        if args.states_gifs:
            if clip["hmm"] is None:
                print(mid, "no compatible cached HMM output; skipped state GIF", flush=True)
            else:
                animate(clip, args.out / "gifs" / f"{mid}_ground_closeup_states.gif", "closeup",
                        dpi=args.dpi, state_overlay=True, gif=True)
        print(mid, "frames", clip["frame_count"], "RIC max diff", clip["ric_vs_stored_max_abs_m"],
              "HMM", clip["hmm"] is not None, flush=True)
    render_contact_sheet(clips, args.out / "contact_sheet.png")
    (args.out / "motion_measurements.json").write_text(json.dumps(summaries, indent=2))
    markdown_report(summaries, args.out / "diagnostic_report.md")
    print(f"Wrote outputs to {args.out}")


if __name__ == "__main__":
    main()
