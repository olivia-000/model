"""Mask2Former inference worker for the ROS2 segmentation pipeline (M2F=ros in run_stair_usd.sh).

Runs on the host in the `mask2former_env` conda env (torch for the RTX 5090 needs Python >= 3.9, so it
cannot load the host's ROS2 foxy rclpy); m2f_ros_bridge.py talks ROS2 and hands it frames over a plain
local TCP socket. Returns a class-ID map, not colours: each pixel is the index of its class in
viplanner_sem_meta.VIPLANNER_SEM_META (unlabelled / unmapped COCO classes -> "static").
    request:  <II h, w> + h*w*3 uint8 RGB     reply: h*w uint8 class IDs
ADE20K models (name contains "ade", e.g. facebook/mask2former-swin-large-ade-semantic) run as semantic
segmentation with ade_vip_map.py's class table; COCO-panoptic ones as before.
Start:  python m2f_worker.py [--model ...] [--port 8766]
"""
import argparse
import socket
import struct
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from ade_vip_map import build_ade_table
from m2f_test import build_class_table, segment, vip_meta

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="facebook/mask2former-swin-large-coco-panoptic")
ap.add_argument("--port", type=int, default=8766)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
proc = AutoImageProcessor.from_pretrained(args.model)
model = Mask2FormerForUniversalSegmentation.from_pretrained(args.model).to(device).eval()
ADE = "ade" in args.model.lower()
_build = build_ade_table if ADE else build_class_table
table = _build({int(k): v for k, v in model.config.id2label.items()})
VIP_ID = {d["name"]: i for i, d in enumerate(vip_meta.VIPLANNER_SEM_META)}
# ID lookup: index 0 = unlabelled, index cid+1 = model class cid
lut = np.full(max(table) + 2, VIP_ID["static"], dtype=np.uint8)
for cid, name in table.items():
    lut[cid + 1] = VIP_ID.get(name, VIP_ID["static"])
stats = {"n": 0, "t": 0.0}


def recv_exact(conn, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("client closed")
        got += k
    return bytes(buf)


def serve(conn):
    while True:
        h, w = struct.unpack("<II", recv_exact(conn, 8))
        rgb = np.frombuffer(recv_exact(conn, h * w * 3), dtype=np.uint8).reshape(h, w, 3)
        t0 = time.time()
        if ADE:  # semantic: every pixel gets a class
            inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs)
            cls = proc.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0].cpu().numpy()
        else:
            cls = segment(model, proc, Image.fromarray(rgb), device)
        conn.sendall(lut[cls + 1].tobytes())
        stats["n"] += 1
        stats["t"] += time.time() - t0
        if stats["n"] % 200 == 0:
            print(f"[m2f_worker] {stats['n']} images, mean {1000 * stats['t'] / stats['n']:.0f} ms", flush=True)


srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", args.port))
srv.listen(1)
print(f"[m2f_worker] {args.model} on {device}, listening on 127.0.0.1:{args.port}", flush=True)
while True:
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        serve(conn)
    except ConnectionError:
        pass
    finally:
        conn.close()
