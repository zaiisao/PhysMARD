"""Separate sampler effects from contact-conditioned training effects."""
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

for motion_id in manifest["motion_ids"]:
    keys = (
        ("initial", "remasking", "Unchanged MARDM; native remasking sampler"),
        ("initial", "conditioned_shared", "Pretrained weights; new AR sampler; zero contact adapter"),
        ("final", "conditioned_shared", "After 500 updates; same AR sampler and same contacts"),
    )
    clips = [generated[f"{motion_id}__{stage}__{branch}"] for stage, branch, _ in keys]
    ymax = max(float(x[..., 1].max()) for x in clips) + 0.1
    renderer.fixed_limits = lambda clip, closeup=False, ymax=ymax: (-0.06, ymax)
    paths = []
    for index, ((stage, branch, label), joints) in enumerate(zip(keys, clips)):
        path = VIDEO_DIR / f"{motion_id}_decomposition_{index}.mp4"
        clip = {
            "id": motion_id,
            "joints": joints,
            "caption": label + " | " + manifest["captions"][motion_id],
            "frame_count": len(joints),
            "fps": 20.0,
            "hmm": None,
        }
        renderer.animate(clip, path, mode="original", dpi=80)
        paths.append(path)
    output = VIDEO_DIR / f"{motion_id}_sampler_vs_training_decomposition.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(paths[0]), "-i", str(paths[1]), "-i", str(paths[2]),
        "-filter_complex", "[0:v][1:v][2:v]hstack=inputs=3[v]",
        "-map", "[v]", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
        str(output),
    ], check=True)
    for path in paths:
        path.unlink()
    print(output)

(VIDEO_DIR / "DECOMPOSITION_README.txt").write_text(
    "Three synchronized controls, all rendered with the same camera and vertical scale.\n"
    "Left: existing pretrained MARDM using its native remasking sampler.\n"
    "Middle: same pretrained MARDM weights using the new autoregressive sampler; its new\n"
    "contact adapter is zero initialized, so contact input has no learned effect yet.\n"
    "Right: after 500 joint updates, using that same autoregressive sampler and the same\n"
    "B6 posterior contact condition as the middle panel.\n"
    "Left-to-middle isolates the sampler change; middle-to-right shows the effect of training\n"
    "under the autoregressive contact-conditioned objective. This remains a qualitative\n"
    "diagnostic, not a labeled contact-accuracy evaluation.\n"
)
