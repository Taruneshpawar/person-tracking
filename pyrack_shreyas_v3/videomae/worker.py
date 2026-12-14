"""Score finalized recorder events in a separate, restartable process."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

from videomae.event_io import event_metadata_paths, utc_now, write_result
from videomae.fuse_events import fuse_event
from videomae.review import ReviewQueue


TRANSFORMERS_VERSION = "5.22.0"
ATTEMPTS = 2


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def score_state(path, event_id, status, attempts=0, **extra):
    write_result(path.with_suffix(".scoring.json"),
                 {"event_id": event_id, "status": status, "attempts": attempts,
                  "updated_at_utc": utc_now(), **extra}, overwrite=True)


class ParentStop:
    def __init__(self, path, parent_pid):
        self.path = path
        self.parent_pid = parent_pid
        self.handle = None
        if os.name == "nt":
            from ctypes import WinDLL, wintypes

            self.kernel = WinDLL("kernel32", use_last_error=True)
            self.kernel.OpenProcess.restype = wintypes.HANDLE
            self.kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.handle = self.kernel.OpenProcess(0x00100000, False, parent_pid)

    def is_set(self):
        if self.path.exists():
            return True
        if os.name == "nt":
            return bool(self.handle and self.kernel.WaitForSingleObject(self.handle, 0) == 0)
        return os.getppid() != self.parent_pid

    def wait(self, timeout):
        if not self.is_set():
            time.sleep(timeout)

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)


@contextmanager
def exclusive_lock(path, owner):
    # The OS releases the lock if the owner exits.
    with path.open("a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"{owner} already owns {path.parent}") from error
        yield


def score_event(path, event, scorer, queue, threshold, min_pose, attempts=0):
    event_id = event["event_id"]
    video_file = path.with_suffix(".videomae.json")
    fusion_file = path.with_suffix(".fusion.json")
    try:
        score_state(path, event_id, "scoring", attempts)
        if video_file.exists():
            model = read_json(video_file)
        else:
            model = scorer(Path(event["video_path"]), event)
            model.update(event_id=event_id, camera_id=event["camera_id"], person_id=event["person_id"],
                         video_path=event["video_path"], pose_trigger_score=event["trigger_score"])
        if model.get("event_id") != event_id or not 0 <= float(model["concealment_probability"]) <= 1:
            raise ValueError("Invalid VideoMAE result for event")
        if not video_file.exists():
            write_result(video_file, model)
        if fusion_file.exists():
            fusion = read_json(fusion_file)
        else:
            fusion = fuse_event(event, model, threshold, min_pose)
            write_result(fusion_file, fusion)
        if fusion.get("event_id") != event_id:
            raise ValueError("Fusion result belongs to a different event")
        queue.add(event, fusion)
        score_state(path, event_id, "complete", attempts, decision=fusion["decision"],
                    videomae_concealment_score=fusion["videomae_concealment_probability"])
        print(f"{event_id} {fusion['decision']} concealment={model['concealment_probability']:.6f}", flush=True)
        return True
    except Exception as error:
        score_state(path, event_id, "failed", attempts, error=f"{type(error).__name__}: {error}")
        print(f"{event_id} scoring attempt {attempts} failed: {error}", flush=True)
        return False


def event_loop(root, stop, scorer, queue, threshold, min_pose, retry_failed, recover_recordings, ready):
    done, pending, known = set(), {}, {}
    # The worker starts before recording in this directory. Existing
    # 'recording' metadata is therefore a clip interrupted by a previous run.
    if recover_recordings:
        for path in sorted(event_metadata_paths(root)):
            event = read_json(path)
            if path.stem == event.get("event_id") and event.get("status") == "recording":
                score_state(path, event["event_id"], "incomplete", error="Recording was interrupted")
    ready()
    while True:
        draining = stop.is_set()
        for path in sorted(event_metadata_paths(root)):
            if path in done or path in pending:
                continue
            modified = path.stat().st_mtime_ns
            if known.get(path) == modified:
                continue
            known[path] = modified
            event = read_json(path)
            if path.stem != event.get("event_id"):
                continue
            if event.get("status") == "recording":
                continue
            if event.get("status") != "complete":
                score_state(path, event["event_id"], "incomplete", error=event.get("status"))
                done.add(path)
                continue
            state_path = path.with_suffix(".scoring.json")
            state = read_json(state_path) if state_path.exists() else {}
            attempts = int(state.get("attempts", 0))
            if state.get("status") == "complete" or (
                state.get("status") == "failed" and attempts >= ATTEMPTS and not retry_failed
            ):
                done.add(path)
                continue
            if retry_failed and state.get("status") == "failed":
                attempts = 0
            pending[path] = (event, attempts)

        for path, (event, attempts) in list(pending.items()):
            # A worker may have exited during its last attempt. A finalized
            # result is reusable, and an interrupted attempt can be rerun.
            attempts = min(attempts + 1, ATTEMPTS)
            if score_event(path, event, scorer, queue, threshold, min_pose, attempts) or attempts >= ATTEMPTS:
                done.add(path)
                del pending[path]
            else:
                pending[path] = (event, attempts)
        if draining and not pending:
            return
        stop.wait(0.4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--min-pose-score", type=float, default=0.0)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--recover-recordings", action="store_true")
    args = parser.parse_args()
    if not (0 < args.threshold < 1 and 0 <= args.min_pose_score <= 1):
        parser.error("Invalid review thresholds")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with exclusive_lock(args.events_dir / ".scoring.lock", "A scoring worker"):
        print(f"Checking VideoMAE dependencies in {sys.executable}", flush=True)
        installed = version("transformers")
        if installed != TRANSFORMERS_VERSION:
            raise RuntimeError(f"VideoMAE requires transformers=={TRANSFORMERS_VERSION}; found {installed}. "
                               "Install requirements-videomae.txt and pass --videomae-python to the runner.")
        from videomae.inference import infer_one, load_retail_model
        import torch

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("The VideoMAE worker has no CUDA device")
        torch.set_num_threads(min(4, torch.get_num_threads()))
        torch, processor, model, runtime, labels = load_retail_model(args.model, device, strict_weights=True)

        def scorer(video_path, event):
            if not math.isclose(event["clip_end_timestamp_sec"], event["requested_clip_end_timestamp_sec"],
                                abs_tol=2 / event["fps"], rel_tol=0.0):
                raise ValueError("Finalized clip lacks the requested post-trigger context")
            result = infer_one(video_path, torch=torch, processor=processor, model=model, device=runtime,
                               labels=labels, input_frames=model.config.num_frames,
                               concealment_threshold=args.threshold)
            result["runtime_device"] = device
            return result

        queue = ReviewQueue(args.events_dir / "review.sqlite3")
        stop = ParentStop(args.stop_file, args.parent_pid)
        try:
            event_loop(args.events_dir, stop, scorer, queue, args.threshold, args.min_pose_score,
                       args.retry_failed, args.recover_recordings,
                       lambda: write_result(args.ready_file, {"device": device, "transformers": installed}))
        finally:
            stop.close()


if __name__ == "__main__":
    main()
