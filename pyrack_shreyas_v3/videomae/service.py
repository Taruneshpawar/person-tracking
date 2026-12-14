"""Start, monitor, and drain the runner's private VideoMAE process."""
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]


def default_python():
    env = ROOT / ".cache" / "videomae-venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(python) if python.is_file() else sys.executable


class ScoringService:
    def __init__(self, args, events_dir):
        self.events_dir = events_dir.resolve()
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.output = self.events_dir / ".worker"
        self.output.mkdir(exist_ok=True)
        self.log_path = self.output / f"{uuid4().hex}.log"
        self.ready = self.log_path.with_suffix(".ready")
        self.stop = self.log_path.with_suffix(".stop")
        model = Path(args.videomae_model)
        python = args.videomae_python or default_python()
        if Path(python).is_file():
            python = str(Path(python).resolve())
        self.command = [python, "-u", "-m", "videomae.worker", "--events-dir", str(self.events_dir),
                        "--model", str(model.resolve()) if model.exists() else args.videomae_model,
                        "--device", args.videomae_device, "--threshold", str(args.review_threshold),
                        "--min-pose-score", str(args.review_min_pose_score), "--ready-file", str(self.ready),
                        "--stop-file", str(self.stop), "--parent-pid", str(os.getpid())]
        self.retry_failed = args.retry_failed_scoring
        self.process = None
        self.restarts = 0
        self.error = None

    def _launch(self):
        self.ready.unlink(missing_ok=True)
        self.stop.unlink(missing_ok=True)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        options = []
        if not self.restarts:
            options.append("--recover-recordings")
            if self.retry_failed:
                options.append("--retry-failed")
        with self.log_path.open("ab") as log:
            self.process = subprocess.Popen(self.command + options, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)

    def start(self, timeout=90):
        self._launch()
        deadline = time.monotonic() + timeout
        while not self.ready.exists() and self.process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if not self.ready.exists() or self.process.poll() is not None:
            self.close(1)
            detail = "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:])
            raise RuntimeError(f"VideoMAE worker failed preflight. Worker log {self.log_path}\n{detail}")
        print(f"videomae_python={self.command[0]} worker_log={self.log_path}", flush=True)

    def check(self):
        if self.process is None or self.process.poll() is None:
            return
        if self.restarts >= 1:
            if self.error is None:
                self.error = f"VideoMAE worker stopped. Read {self.log_path}."
                print(self.error, flush=True)
            return
        self.restarts += 1
        print(f"VideoMAE worker exited. Restarting from saved events. Log {self.log_path}", flush=True)
        try:
            self._launch()
        except OSError as error:
            self.error = str(error)
            print(f"VideoMAE worker restart failed: {error}", flush=True)

    def close(self, timeout):
        if self.process is None:
            return
        process = self.process
        self.process = None
        self.stop.touch()
        try:
            exit_code = process.wait(timeout=timeout)
            if exit_code:
                self.error = f"VideoMAE worker exited with code {exit_code}. Log {self.log_path}."
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait()
            self.error = f"VideoMAE shutdown timed out. Finalized clips remain queued in {self.events_dir}."
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            self.error = f"VideoMAE shutdown interrupted. Finalized clips remain queued in {self.events_dir}."
        if self.error:
            print(self.error, flush=True)
        self.ready.unlink(missing_ok=True)
        self.stop.unlink(missing_ok=True)
