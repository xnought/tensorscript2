#!/usr/bin/env python3
"""
Download real-world COLMAP 3DGS datasets (e.g. Tanks & Temples `train`)
into demo/public/datasets/ with resized JPEGs and normalized 3D points.

Pure Python stdlib + macOS `sips` for resizing.
"""
import concurrent.futures
import json
import math
import os
import struct
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "demo" / "public" / "datasets"
HF_BASE = "https://huggingface.co/datasets/alexmkwizu/gaussian_training_datasets/resolve/main"


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tensorscriptv2-dataset-fetcher"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def fetch_json(url: str):
    return json.loads(fetch_bytes(url).decode("utf-8"))


def vec_sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def vec_add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def vec_scale(a, s):
    return [a[0] * s, a[1] * s, a[2] * s]


def vec_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def vec_norm(a):
    l = math.sqrt(max(1e-12, vec_dot(a, a)))
    return [a[0] / l, a[1] / l, a[2] / l]


def qvec2rotmat(q):
    qw, qx, qy, qz = q
    return [
        [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
        [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
        [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
    ]


def mat3_mul_vec(M, v):
    return [
        M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
        M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
        M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
    ]


def mat3_T(M):
    return [[M[j][i] for j in range(3)] for i in range(3)]


# --- COLMAP binary parsers ---
CAM_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
}


def parse_colmap_cameras(data: bytes):
    off = 0
    (num_cams,) = struct.unpack_from("<Q", data, off)
    off += 8
    cams = {}
    for _ in range(num_cams):
        cam_id, model_id, w, h = struct.unpack_from("<IiQQ", data, off)
        off += 24
        model_name, num_params = CAM_MODELS.get(model_id, ("PINHOLE", 4))
        params = struct.unpack_from(f"<{num_params}d", data, off)
        off += 8 * num_params
        fx = params[0]
        fy = params[1] if model_name in ("PINHOLE", "OPENCV") else params[0]
        cams[cam_id] = {"width": w, "height": h, "fx": fx, "fy": fy}
    return cams


def parse_colmap_images(data: bytes):
    off = 0
    (num_imgs,) = struct.unpack_from("<Q", data, off)
    off += 8
    images = []
    for _ in range(num_imgs):
        (img_id,) = struct.unpack_from("<I", data, off)
        off += 4
        qvec = struct.unpack_from("<4d", data, off)
        off += 32
        tvec = struct.unpack_from("<3d", data, off)
        off += 24
        (cam_id,) = struct.unpack_from("<I", data, off)
        off += 4
        end = data.index(b"\x00", off)
        name = data[off:end].decode("utf-8")
        off = end + 1
        (num_pts2d,) = struct.unpack_from("<Q", data, off)
        off += 8 + num_pts2d * 24
        images.append({"id": img_id, "qvec": qvec, "tvec": tvec, "cam_id": cam_id, "name": name})
    images.sort(key=lambda x: x["name"])
    return images


def parse_colmap_points3d(data: bytes, max_points=2500):
    off = 0
    (num_pts,) = struct.unpack_from("<Q", data, off)
    off += 8
    pts = []
    stride = max(1, num_pts // max_points)
    for i in range(num_pts):
        (pt_id,) = struct.unpack_from("<Q", data, off)
        off += 8
        xyz = struct.unpack_from("<3d", data, off)
        off += 24
        rgb = struct.unpack_from("<3B", data, off)
        off += 3
        (err,) = struct.unpack_from("<d", data, off)
        off += 8
        (track_len,) = struct.unpack_from("<Q", data, off)
        off += 8 + track_len * 8
        if i % stride == 0 and err < 2.0:
            pts.append((list(xyz), [rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0]))
    return pts


def normalize_scene(views, points3d):
    """
    Center scene at origin, orient average camera-up to +Y, and scale so median
    camera distance from origin is 3.0.
    """
    # Compute robust center: median of 3D points if available, else mean of camera eyes
    if len(points3d) >= 50:
        xs = sorted(p[0][0] for p in points3d)
        ys = sorted(p[0][1] for p in points3d)
        zs = sorted(p[0][2] for p in points3d)
        m = len(points3d) // 2
        center = [xs[m], ys[m], zs[m]]
    else:
        center = [
            sum(v["eye"][k] for v in views) / len(views) for k in range(3)
        ]

    # Average camera up vector -> new +Y
    avg_up = [sum(v["up"][k] for v in views) / len(views) for k in range(3)]
    y_axis = vec_norm(avg_up)
    ref = [1.0, 0.0, 0.0] if abs(y_axis[0]) < 0.9 else [0.0, 0.0, 1.0]
    x_axis = vec_norm(vec_cross(y_axis, ref))
    z_axis = vec_norm(vec_cross(x_axis, y_axis))

    def to_norm_dir(d):
        return [vec_dot(d, x_axis), vec_dot(d, y_axis), vec_dot(d, z_axis)]

    # Measure median camera radius
    dists = sorted(
        math.sqrt(vec_dot(vec_sub(v["eye"], center), vec_sub(v["eye"], center)))
        for v in views
    )
    med_dist = max(1e-4, dists[len(dists) // 2])
    scale = 3.0 / med_dist

    def to_norm_pos(p):
        rel = vec_scale(vec_sub(p, center), scale)
        return [vec_dot(rel, x_axis), vec_dot(rel, y_axis), vec_dot(rel, z_axis)]

    norm_views = []
    for v in views:
        norm_views.append({
            "index": v["index"],
            "image": v["image"],
            "eye": [round(x, 5) for x in to_norm_pos(v["eye"])],
            "right": [round(x, 5) for x in vec_norm(to_norm_dir(v["right"]))],
            "up": [round(x, 5) for x in vec_norm(to_norm_dir(v["up"]))],
            "forward": [round(x, 5) for x in vec_norm(to_norm_dir(v["forward"]))],
            "focalX": round(v["focalX"], 5),
            "focalY": round(v["focalY"], 5),
        })

    norm_pts = []
    for xyz, rgb in points3d:
        p = to_norm_pos(xyz)
        # Keep BOTH foreground object AND distant background (chair, oven mitt, window, trees) up to r=25!
        if vec_dot(p, p) < 625.0:
            norm_pts.append([
                round(p[0], 4), round(p[1], 4), round(p[2], 4),
                round(rgb[0], 3), round(rgb[1], 3), round(rgb[2], 3),
            ])
    # Uniformly subsample across ALL distances (never truncate distant background points!)
    if len(norm_pts) > 32768:
        step = len(norm_pts) / 32768.0
        norm_pts = [norm_pts[int(i * step)] for i in range(32768)]
    return norm_views, norm_pts


def resize_jpeg_if_needed(src_bytes: bytes, out_path: Path, max_dim: int = 512):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(src_bytes)
        tmp_path = tmp.name
    try:
        # Use macOS `sips` to resize cleanly while preserving aspect ratio
        subprocess.run(
            ["sips", "-Z", str(max_dim), "-s", "format", "jpeg", "-s", "formatOptions", "85", tmp_path, "--out", str(out_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        info = subprocess.check_output(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(out_path)]).decode()
        w = int([l for l in info.splitlines() if "pixelWidth" in l][0].split(":")[1].strip())
        h = int([l for l in info.splitlines() if "pixelHeight" in l][0].split(":")[1].strip())
        return w, h
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def fetch_colmap_scene(
    repo_prefix: str,
    scene: str,
    display_name: str,
    source_label: str,
    img_subdir: str = "images",
    num_views: int = 64,
):
    print(f"\n=== Fetching {source_label}: {scene} ({num_views} real photos) ===")
    out_dir = OUT_ROOT / scene
    out_dir.mkdir(parents=True, exist_ok=True)

    cams_bin = fetch_bytes(f"{HF_BASE}/{repo_prefix}/{scene}/sparse/0/cameras.bin")
    imgs_bin = fetch_bytes(f"{HF_BASE}/{repo_prefix}/{scene}/sparse/0/images.bin")
    pts_bin = fetch_bytes(f"{HF_BASE}/{repo_prefix}/{scene}/sparse/0/points3D.bin")

    cams = parse_colmap_cameras(cams_bin)
    imgs = parse_colmap_images(imgs_bin)
    pts3d = parse_colmap_points3d(pts_bin, max_points=45000)
    print(f"  Parsed COLMAP: {len(cams)} cams, {len(imgs)} images, {len(pts3d)} sampled 3D points")

    # Pick `num_views` evenly spaced images across the capture
    idxs = [round(i * (len(imgs) - 1) / (num_views - 1)) for i in range(num_views)]
    selected = [imgs[i] for i in idxs]

    img_w, img_h = 512, 288

    def dl_one(pair):
        slot, item = pair
        url = f"{HF_BASE}/{repo_prefix}/{scene}/{img_subdir}/{item['name']}"
        raw = fetch_bytes(url)
        fname = f"img_{slot:02d}.jpg"
        w, h = resize_jpeg_if_needed(raw, out_dir / fname, max_dim=512)
        return slot, fname, w, h

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for slot, fname, w, h in ex.map(dl_one, enumerate(selected)):
            results[slot] = (fname, w, h)
            img_w, img_h = w, h

    raw_views = []
    for slot, item in enumerate(selected):
        cam = cams[item["cam_id"]]
        R_w2c = qvec2rotmat(item["qvec"])
        t = item["tvec"]
        R_c2w = mat3_T(R_w2c)
        eye = vec_scale(mat3_mul_vec(R_c2w, t), -1.0)
        right = [R_c2w[0][0], R_c2w[1][0], R_c2w[2][0]]
        up = [-R_c2w[0][1], -R_c2w[1][1], -R_c2w[2][1]]
        fwd = [R_c2w[0][2], R_c2w[1][2], R_c2w[2][2]]

        focal_x = 2.0 * cam["fx"] / cam["width"]
        focal_y = 2.0 * cam["fy"] / cam["height"]
        fname = results[slot][0]
        raw_views.append({
            "index": slot,
            "image": fname,
            "eye": eye,
            "right": right,
            "up": up,
            "forward": fwd,
            "focalX": focal_x,
            "focalY": focal_y,
        })

    norm_views, norm_pts = normalize_scene(raw_views, pts3d)
    meta = {
        "id": scene,
        "name": display_name,
        "source": source_label,
        "width": img_w,
        "height": img_h,
        "views": norm_views,
        "points3D": norm_pts,
    }
    (out_dir / "dataset.json").write_text(json.dumps(meta))
    print(f"  Saved {scene}: {img_w}x{img_h}, {len(norm_views)} views, {len(norm_pts)} 3D points -> {out_dir}")


if __name__ == "__main__":
    fetch_colmap_scene(
        "tandt",
        "train",
        "Train (Tanks & Temples)",
        "Tanks & Temples (Real Photos + COLMAP)",
        img_subdir="images",
        num_views=64,
    )
    print("\nTanks & Temples Train 64-view (32K pts) dataset ready!")
