"""
live_hpx.py - runs on the ANALYSIS-PC during the UED measurement.

Procedure per new .npy on the massspec server:
    Server -> local intermediate folder analysis PC -> Hotpixel-Filter -> local "clean" folder analysis PC -> delete raw on analysis PC
The .txt-files (one per .npy + 3 additional ones) are copied to "clean" folder.

Run script (Windows):
    python live_hpx.py "Z:\\Users\\Emma\\Zyla1\\...\\Meas1" "D:\\...\\clean\\Meas1"

Restart: A .npy is defined as processed, when the final clean file exists (is only created after complete processing). 
So one can just restart this script in case it crashes.
"""
import argparse
import csv
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter


# ----------------------------------------------------------------------------
# hot-pixel filter
# ----------------------------------------------------------------------------
def find_outlier_pixels_mad_local(data, blurred, tolerance, size):
    difference = np.abs(data - blurred)
    MAD = median_filter(difference, size=size)
    k = 1.4826
    threshold = tolerance * MAD * k
    return np.nonzero(difference > threshold)


def hotpixel_filter(data, tolerance=3, size=10):
    if data.dtype != "float64":
        data = np.array(data, dtype="float64")
    blurred = median_filter(data, size=size)
    outliers = find_outlier_pixels_mad_local(data, blurred, tolerance, size)
    fixed_image = np.copy(data)
    fixed_image[outliers] = blurred[outliers]
    return outliers, fixed_image


# ----------------------------------------------------------------------------
# Worker (runs in own process): copy + filter + save
# ----------------------------------------------------------------------------
def process_npy(src: str, dst: str, tmp_dir: str, tolerance: float, size: int) -> dict:
    src_p, dst_p = Path(src), Path(dst)
    tmp_raw = Path(tmp_dir) / f"{os.getpid()}_{src_p.parent.name.replace(' ', '_')}_{src_p.name}"
    part = dst_p.with_name(dst_p.name + ".part")
    try:
        t0 = time.time()
        shutil.copyfile(src_p, tmp_raw)          # massspec -> local SSD
        t1 = time.time()
        img = np.load(tmp_raw)
        outliers, cleaned = hotpixel_filter(img, tolerance=tolerance, size=size)
        with open(part, "wb") as f:              # filehandle, otherwise np.save would add ".npy"
            np.save(f, cleaned)
        os.replace(part, dst_p)                  # atomar: as of here the image is finished
        t2 = time.time()
        return dict(ok=True, hot_pixels=len(outliers[0]), t_copy=t1 - t0, t_filter=t2 - t1)
    except Exception as e:                       # noqa: BLE001
        return dict(ok=False, error=repr(e))
    finally:
        for p in (tmp_raw, part):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


# ----------------------------------------------------------------------------
# helpfunctions (mainprocess)
# ----------------------------------------------------------------------------
def cycle_number(p: Path) -> int:
    m = re.search(r"(\d+)\s*$", p.name)
    return int(m.group(1)) if m else -1


def list_cycles(src: Path):
    try:
        dirs = [Path(e.path) for e in os.scandir(src) if e.is_dir() and e.name.startswith("Cycle ")]
    except OSError as e:
        print(f"[warn] kann {src} nicht lesen: {e}")
        return []
    return sorted(dirs, key=cycle_number)


def scan(cycle_dirs):
    """Delivers [(path, size, mtime_ns)] for all .npy/.txt in the Cycle-folders."""
    out = []
    for cd in cycle_dirs:
        try:
            with os.scandir(cd) as it:
                for e in it:
                    if e.is_file() and e.name.lower().endswith((".npy", ".txt")):
                        st = e.stat()
                        out.append((Path(e.path), st.st_size, st.st_mtime_ns))
        except OSError as ex:
            print(f"[warn] Scan of {cd} failed: {ex}")
    return sorted(out, key=lambda t: (cycle_number(t[0].parent), t[0].name))


def txt_up_to_date(src: Path, dst: Path) -> bool:
    try:
        s, d = src.stat(), dst.stat()
    except OSError:
        return False
    return s.st_size == d.st_size and abs(s.st_mtime - d.st_mtime) < 3  # SMB-time resolution


class Logger:
    def __init__(self, path: Path):
        new = not path.exists()
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(["timestamp", "file", "status", "hot_pixels", "t_copy_s", "t_filter_s", "info"])

    def write(self, rel, status, hp="", tc="", tf="", info=""):
        self.w.writerow([datetime.now().isoformat(timespec="seconds"), rel, status, hp,
                         f"{tc:.2f}" if tc != "" else "", f"{tf:.2f}" if tf != "" else "", info])
        self.f.flush()


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="Measurement folder on the server (contains 'Cycle X')")
    ap.add_argument("dst", type=Path, help="Local final folder for hot pixel removed files")
    ap.add_argument("--tmp", type=Path, default=None, help="Local intermediate folder (Default: <dst>/_raw_tmp)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--tolerance", type=float, default=3)
    ap.add_argument("--size", type=int, default=10)
    ap.add_argument("--poll", type=float, default=5, help="Seconds between polling the server")
    ap.add_argument("--idle-min", type=float, default=30,
                    help="Terminate, when so many minutes have passed without any new files (0 = never)")
    ap.add_argument("--full-every", type=int, default=60,
                    help="Scan all N polls ALL Cycles new (otherwise only the last 2)")
    args = ap.parse_args()

    src, dst = args.src, args.dst
    tmp_dir = args.tmp or (dst / "_raw_tmp")
    dst.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(dst / "processing_log.csv")

    print(f"Source : {src}\nTarget : {dst}\nWorker : {args.workers}\nStrg+C to terminate.\n")

    seen = {}          # path -> (size, mtime) of the last poll (checking stability)
    inflight = {}      # Future -> (src, rel)
    submitted = set()  # path, running now
    fails = {}         # path -> failed attempts
    gave_up = set()
    n_done = 0
    last_activity = time.time()
    final_stage = 0
    force_full = False
    poll_no = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        try:
            while True:
                poll_no += 1
                cycles = list_cycles(src)
                full = (poll_no == 1) or (poll_no % args.full_every == 0) or force_full
                scan_cycles = cycles if full else cycles[-2:]
                activity = False

                for path, size, mtime in scan(scan_cycles):
                    key = str(path)
                    cur = (size, mtime)
                    stable = size > 0 and seen.get(key) == cur
                    seen[key] = cur
                    if not stable:
                        continue                      # not yet complete file

                    rel = str(path.relative_to(src))
                    out = dst / path.relative_to(src)

                    if path.suffix.lower() == ".txt":
                        if not txt_up_to_date(path, out):
                            try:
                                out.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(path, out)
                                activity = True
                            except OSError as e:
                                print(f"[warn] txt {rel}: {e}")
                        continue

                    # .npy
                    if out.exists() or key in submitted or key in gave_up:
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    fut = pool.submit(process_npy, key, str(out), str(tmp_dir),
                                      args.tolerance, args.size)
                    inflight[fut] = (key, rel)
                    submitted.add(key)
                    activity = True

                # collect finished workers
                for fut in [f for f in inflight if f.done()]:
                    key, rel = inflight.pop(fut)
                    submitted.discard(key)
                    activity = True
                    try:
                        r = fut.result()
                    except Exception as e:            # noqa: BLE001
                        r = dict(ok=False, error=repr(e))
                    if r["ok"]:
                        n_done += 1
                        log.write(rel, "ok", r["hot_pixels"], r["t_copy"], r["t_filter"])
                        print(f"[{n_done}] {rel}  hp={r['hot_pixels']}  "
                              f"copy={r['t_copy']:.1f}s filter={r['t_filter']:.1f}s")
                    else:
                        fails[key] = fails.get(key, 0) + 1
                        log.write(rel, "error", info=r["error"])
                        print(f"[fehler {fails[key]}/5] {rel}: {r['error']}")
                        if fails[key] >= 5:
                            gave_up.add(key)
                            print(f"   -> gebe auf: {rel}")

                if activity or inflight:
                    last_activity = time.time()
                    final_stage = 0
                    force_full = False
                elif args.idle_min > 0 and time.time() - last_activity > args.idle_min * 60:
                    if final_stage >= 2:              # 2 full scans without anything new -> done
                        print("No new data anymore - done.")
                        break
                    final_stage += 1
                    force_full = True
                    if final_stage == 1:
                        seen.clear()                  # start stability check from new

                time.sleep(args.poll)
        except KeyboardInterrupt:
            print("\nTermination by user - waiting for currently processed files ...")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Done. {n_done} .npy files cleaned in this session. Log: {dst / 'processing_log.csv'}")


if __name__ == "__main__":
    sys.exit(main())
