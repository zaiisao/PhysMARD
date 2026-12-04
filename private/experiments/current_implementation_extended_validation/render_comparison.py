"""Render paired, fixed-seed outputs from the current implementation trial."""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parent
VIDEO_DIR = RUN / "videos"
VIDEO_DIR.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location(
    "physmard_ground_renderer", ROOT / "private/scripts/render_physmard_ground_diagnostic.py"
)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)

with np.load(RUN / "generated_comparison.npz") as archive:
    generated = {key: archive[key] for key in archive.files}
manifest = json.loads((RUN / "generated_comparison.json").read_text())
captions = manifest["captions"]


def render_one(motion_id, stage, branch, label, path):
    joints = generated[f"{motion_id}__{stage}__{branch}"]
    clip = {
        "id": motion_id,
        "joints": joints,
        "caption": label + " | " + captions[motion_id],
        "frame_count": len(joints),
        "fps": 20.0,
        "hmm": None,
    }
    renderer.animate(clip, path, mode="original", dpi=80)


def compare(motion_id, pair_name, left, right):
    left_path = VIDEO_DIR / f"{motion_id}_{pair_name}_left.mp4"
    right_path = VIDEO_DIR / f"{motion_id}_{pair_name}_right.mp4"
    out_path = VIDEO_DIR / f"{motion_id}_{pair_name}.mp4"
    render_one(motion_id, *left, left_path)
    render_one(motion_id, *right, right_path)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(left_path), "-i", str(right_path),
        "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]",
        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(out_path),
    ], check=True)
    left_path.unlink()
    right_path.unlink()
    print(out_path)


for motion_id in manifest["motion_ids"]:
    compare(
        motion_id, "remasking_initial_vs_final",
        ("initial", "remasking", "Original MARDM remasking | before updates"),
        ("final", "remasking", "Original MARDM remasking | after 128 updates"),
    )
    compare(
        motion_id, "conditioned_fixed_initial_vs_final",
        ("initial", "conditioned_shared", "Autoregressive contact-conditioned | before updates"),
        ("final", "conditioned_shared", "Autoregressive contact-conditioned | after 128 updates; same inferred contacts"),
    )
    compare(
        motion_id, "conditioned_end_to_end_initial_vs_final",
        ("initial", "conditioned_shared", "Initial MARDM and contact inference"),
        ("final", "conditioned_updated", "After 128 updates; contact inference resampled"),
    )

(VIDEO_DIR / "README.txt").write_text(
    "Each MP4 is a synchronized side-by-side pair at 20 fps with a shared camera setup. "
    "Left is the initial pretrained checkpoint; right is after 128 joint updates, except "
    "the end-to-end pairs also resample the contact posterior after training. These are "
    "unpaired stochastic generations; compare broad motion plausibility, not exact poses. "
    "The observed motion caption is shown in each panel.\n"
)
