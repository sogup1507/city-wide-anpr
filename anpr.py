#!/usr/bin/env python3
"""Indian number plate recognition: YOLO plate detector + EasyOCR reader.

Usage:
    python anpr.py --video clip.mp4
    python anpr.py --video clip.mp4 --csv plates.csv --ocr-every 10
"""
import argparse, os, re, statistics
from collections import defaultdict, Counter
from datetime import datetime, timedelta

import cv2
import easyocr
import torch
import pandas as pd
from huggingface_hub import snapshot_download
from ultralytics import YOLO

from plate_normalizer import normalize_plate_text

HF_REPO = "subash1652007/indian-plate-ocr"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- plate format helpers (Indian plates only) ----------
PATTERN = re.compile(r'^[A-Z]{2}\d{1,2}[A-Z]?[A-Z]{1,3}\d{4}$')   # e.g. TN09AB1234, DL3CCA1750
MIN_LEN, MAX_LEN = 8, 11      # matches the lengths the reader was trained on


def is_valid(t):
    return bool(PATTERN.match(t))


def vote(reads):
    """reads = [(text, conf), ...] -> (consensus_text, n_reads_used, avg_conf)"""
    pool = [r for r in reads if is_valid(r[0])] or [r for r in reads if MIN_LEN <= len(r[0]) <= MAX_LEN]
    if not pool:
        return None, 0, 0.0
    L = Counter(len(t) for t, _ in pool).most_common(1)[0][0]
    same = [(t, c) for t, c in pool if len(t) == L]
    text = ''.join(Counter(t[i] for t, _ in same).most_common(1)[0][0] for i in range(L))
    return text, len(same), sum(c for _, c in same) / len(same)


# ---------- models ----------
class EasyOCRReader:
    """Wraps EasyOCR for number plate crops.

    __call__ returns a voting-ready string and the average raw EasyOCR confidence.

    Voting-ready string: all detected text regions joined in reading order
    (top-to-bottom rows, left-to-right within each row), then uppercased
    and stripped of all non-alphanumeric characters.  No position-aware
    character substitutions are applied here — that is deferred to
    normalize_plate_text() after voting.

    Raw EasyOCR segment texts and their individual confidences are stored in
    self._last_raw_segments after every call, for diagnostic printing.
    """

    def __init__(self, gpu=True):
        self.reader = easyocr.Reader(["en"], gpu=gpu)
        self._last_raw_segments = []   # [(raw_text, conf), ...] from last call

    def __call__(self, crop):
        results = self.reader.readtext(crop, detail=1)
        # Store raw segments unconditionally for diagnostics
        self._last_raw_segments = [(text, conf) for _, text, conf in results]

        if not results:
            return "", 0.0

        # --- centroid-based row grouping ---
        # EasyOCR returns bbox as 4 corner points [[x,y], ...].
        # Use centroid Y to group regions into rows robustly under skew/perspective.
        detections = []
        for bbox, text, conf in results:
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            h  = max(ys) - min(ys)
            detections.append({"cx": cx, "cy": cy, "h": h, "text": text, "conf": conf})

        h_med = statistics.median(d["h"] for d in detections)
        # Two centroid Ys belong to the same row if they differ by less than
        # 45 % of the median region height.  Fallback of 10 px for tiny crops.
        # Using 45 % (not 60 %) correctly separates two-row number plate regions
        # whose row-to-row centroid gap is typically ~55-65 % of a region height.
        threshold = 0.45 * h_med if h_med > 0 else 10.0

        # Build rows incrementally (detections pre-sorted top-to-bottom)
        rows = []
        for det in sorted(detections, key=lambda d: d["cy"]):
            placed = False
            for row in rows:
                if abs(det["cy"] - row["mean_cy"]) < threshold:
                    row["items"].append(det)
                    row["mean_cy"] = sum(d["cy"] for d in row["items"]) / len(row["items"])
                    placed = True
                    break
            if not placed:
                rows.append({"mean_cy": det["cy"], "items": [det]})

        # Sort rows top-to-bottom; within each row sort left-to-right by centroid X
        rows.sort(key=lambda r: r["mean_cy"])
        ordered_texts = []
        ordered_confs = []
        for row in rows:
            row["items"].sort(key=lambda d: d["cx"])
            for d in row["items"]:
                ordered_texts.append(d["text"])
                ordered_confs.append(d["conf"])

        # Voting-ready string: join all segments, uppercase, strip non-alnum.
        # No position-aware substitutions — those happen post-vote.
        joined = " ".join(ordered_texts)
        voting_text = re.sub(r"[^A-Z0-9]", "", joined.upper())
        avg_conf = sum(ordered_confs) / len(ordered_confs)

        return voting_text, avg_conf


def get_weights(args):
    if args.weights_dir:
        return args.weights_dir
    try:
        return snapshot_download(
            args.hf_repo,
            token=os.environ.get("HF_TOKEN"),
            allow_patterns=["yolo_best.pt"]
        )
    except Exception as e:
        raise SystemExit(
            f"Could not download weights from '{args.hf_repo}': {e}\n"
            "If the repo is private, set HF_TOKEN or run `hf auth login` first.")

def merge_near_duplicates(rows, best_crop, max_diff=2):
    """Collapse low-vote reads that differ by <= max_diff characters from a better-supported read."""
    rows = sorted(rows, key=lambda r: (-r["votes"], -best_crop[r["track_id"]][0]))
    kept = []
    for r in rows:
        if r["votes"] <= 2 and any(
                len(r["plate_text"]) == len(k["plate_text"]) and
                sum(a != b for a, b in zip(r["plate_text"], k["plate_text"])) <= max_diff
                for k in kept):
            continue
        kept.append(r)
    return kept

# ---------- main pipeline ----------
def process_video(args, yolo, reader):
    video_start_time = datetime.now()
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    print(f"Input: {args.video} | {w}x{h} | {fps:.0f} fps | {total} frames | device: {DEVICE}")
    if DEVICE == "cpu":
        print("No GPU found: this will be slow. Try --ocr-every 10 or higher.")

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_path = args.out or f"output_{stem}.mp4"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    reads     = defaultdict(list)   # (voting_text, avg_conf) per track
    raw_reads = defaultdict(list)   # raw EasyOCR segment (text, conf) per track, for diagnostics
    best_crop = {}
    first_seen_frame = {}
    last_seen_frame = {}
    frame_no = 0
    for res in yolo.track(source=args.video, stream=True, persist=True,
                          tracker="bytetrack_custom.yaml", conf=args.det_conf, imgsz=960, verbose=False):
        frame_no += 1
        frame = res.orig_img.copy()
        if res.boxes.id is not None:
            for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.int().tolist(),
                                              res.boxes.id.int().tolist()):
                if tid not in first_seen_frame:
                    first_seen_frame[tid] = frame_no
                last_seen_frame[tid] = frame_no
                crop = frame[max(y1, 0):y2, max(x1, 0):x2]
                if crop.size == 0:
                    continue
                area = (x2 - x1) * (y2 - y1)
                if tid not in best_crop or area > best_crop[tid][0]:
                    best_crop[tid] = (area, crop.copy())
                if frame_no % args.ocr_every == 0 and (x2 - x1) >= args.min_width:
                    text, conf = reader(crop)
                    # Capture raw segments immediately after each reader call
                    for seg_text, seg_conf in reader._last_raw_segments:
                        raw_reads[tid].append((seg_text, seg_conf))
                    if MIN_LEN <= len(text) <= MAX_LEN:
                        reads[tid].append((text, conf))
                label = vote(reads[tid])[0] if reads[tid] else None
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"#{tid} {label or '...'}", (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        writer.write(frame)
    writer.release()

    # one extra vote per track: read its largest crop
    for tid, (_, c) in best_crop.items():
        if c.shape[1] >= args.min_width:
            t, cf = reader(c)
            for seg_text, seg_conf in reader._last_raw_segments:
                raw_reads[tid].append((seg_text, seg_conf))
            if MIN_LEN <= len(t) <= MAX_LEN:
                reads[tid].append((t, cf))


    if args.save_crops:
        os.makedirs(args.save_crops, exist_ok=True)

        # Save the best crop for EVERY detected tracking ID
        for tid, (_, crop) in best_crop.items():
            cv2.imwrite(
                os.path.join(args.save_crops, f"{stem}_track{tid}.jpg"),
                crop
            )

    rows, seen = [], set()

    for tid, rs in reads.items():
        text, n, conf = vote(rs)

        if not text or text in seen:
            continue

        # Apply position-aware normalizer only after voting.
        # Confidence is NOT modified by normalisation.
        norm_result = normalize_plate_text(text)
        final_text  = norm_result["corrected"] if norm_result["corrected"] else norm_result["cleaned"]

        if final_text in seen:
            continue

        seen.add(final_text)

        detection_time = video_start_time + timedelta(
            seconds=(first_seen_frame[tid] - 1) / fps
        )

        rows.append({
            "track_id":      tid,
            "plate_text":    final_text,          # post-normalisation
            "plate_text_raw": text,               # pre-normalisation voted output
            "valid_format":  int(is_valid(final_text)),   # regex check on corrected text
            "votes":         n,
            "confidence":    round(conf, 2),      # raw voted confidence — normalisation does not touch this
            "timestamp":     detection_time,
        })

    print("\n--- RAW OCR PREDICTIONS ---")

    for tid in sorted(best_crop):
        print(f"\nTrack {tid}:")

        if raw_reads[tid]:
            print("  EasyOCR raw segments:")
            for seg_text, seg_conf in raw_reads[tid]:
                print(f"    Segment: {seg_text!r} | Conf: {seg_conf:.3f}")
        if reads[tid]:
            print("  Voting-ready predictions:")
            for text, conf in reads[tid]:
                print(f"    Prediction: {text} | Confidence: {conf:.3f}")
        else:
            print("  No OCR predictions")

    print("\n--- TRACK DURATION SUMMARY ---")

    for tid in sorted(best_crop):
        start = first_seen_frame[tid]
        end = last_seen_frame[tid]

        print(
            f"Track {tid}: "
            f"Frames {start}-{end} | "
            f"Duration: {(end - start + 1) / fps:.2f}s | "
            f"OCR reads: {len(reads[tid])}"
        )

    print("\n--- TRACKING DIAGNOSTICS ---")
    print("Track IDs with crops:", sorted(best_crop.keys()))
    print(
    "Track IDs with actual OCR reads:",
    sorted(tid for tid, items in reads.items() if items)
    )

    print("\nRows before duplicate merging:")
    for row in rows:
        print(
            f"Track {row['track_id']} | "
            f"Plate: {row['plate_text']} | "
            f"Votes: {row['votes']}"
        )
    rows = merge_near_duplicates(rows, best_crop)
    print("\nRows after duplicate merging:")
    for row in rows:
        print(
            f"Track {row['track_id']} | "
            f"Plate: {row['plate_text']} | "
            f"Votes: {row['votes']}"
        )
    print(f"{frame_no} frames processed, {len(rows)} vehicles found -> {out_path}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Indian number plate recognition from video")
    ap.add_argument("--video", required=True, help="input video file")
    ap.add_argument("--out", help="annotated output video (default: output_<name>.mp4)")
    ap.add_argument("--csv", help="also save results to this CSV file")
    ap.add_argument("--save-crops", help="folder to save the best plate crop per vehicle (off by default)")
    ap.add_argument("--ocr-every", type=int, default=5, help="read plates every Nth frame")
    ap.add_argument("--min-width", type=int, default=60, help="ignore plates narrower than this (px)")
    ap.add_argument("--det-conf", type=float, default=0.25, help="detector confidence threshold")
    ap.add_argument("--hf-repo", default=HF_REPO, help="Hugging Face repo holding the weights")
    ap.add_argument("--weights-dir", help="local folder with yolo_best.pt (skips download)")
    ap.add_argument(
        "--camera-id",
        type=int,
        default=None,
        help="Camera ID registered in the MySQL database"
    )

    ap.add_argument(
        "--save-db",
        action="store_true",
        help="Save detected vehicles to MySQL database"
    )
    args = ap.parse_args()

    if args.save_db and args.camera_id is None:
        ap.error("--camera-id is required when using --save-db")

    if not os.path.exists(args.video):
        raise SystemExit(f"Video not found: {args.video}")

    wdir = get_weights(args)
    yolo = YOLO(os.path.join(wdir, "yolo_best.pt"))
    reader = EasyOCRReader(gpu=(DEVICE == "cuda"))

    df = process_video(args, yolo, reader)
    if df.empty:
        print("No plates read.")
        return
    df = df.sort_values("confidence", ascending=False)
    if args.save_db:
        from database import save_detections_batch

        detections = [
            {
                "plate_number": row["plate_text"],
                "timestamp": row["timestamp"],
                "confidence": row["confidence"],
                "track_id": int(row["track_id"])
            }
            for _, row in df.iterrows()
        ]

        save_detections_batch(
            camera_id=args.camera_id,
            detections=detections
        )
    print(df.to_string(index=False))
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"saved {args.csv}")


if __name__ == "__main__":
    main()
