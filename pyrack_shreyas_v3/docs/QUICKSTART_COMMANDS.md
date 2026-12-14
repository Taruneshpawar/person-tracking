# Quickstart Commands

Run all commands from Windows PowerShell.

## 1. Go To Project

```powershell
cd "C:\VIT COLLEGE\pyrack_shreyas"
```

## 2. Verify Correct Python

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -c "import sys, cv2, torch; print('python:', sys.executable); print('cv2:', cv2.__version__); print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

Expected important lines:

```text
python: C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe
cv2: 4.11.0
torch: 2.1.0+cu121
cuda: True
gpu: NVIDIA GeForce RTX 3050 4GB Laptop GPU
```

## 3. Run Phone Camera Demo

Phone camera is camera index 1:

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5
```

Press `Q` in the OpenCV window to exit.

## 4. Run Phone Camera Demo With CSV And Video

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5 --output "outputs\pose_anomaly\phone_test.mp4" --log-csv "outputs\pose_anomaly\phone_test.csv"
```

## 5. Auto-Stop Demo After 300 Frames

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source 1 --inference-stride 5 --max-frames 300 --output "outputs\pose_anomaly\phone_test_300.mp4" --log-csv "outputs\pose_anomaly\phone_test_300.csv"
```

## 6. Recorded Video Demo

Replace the source path with an actual video:

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --source "C:\path\to\video.mp4" --inference-stride 5 --output "outputs\pose_anomaly\recorded_demo.mp4" --log-csv "outputs\pose_anomaly\recorded_demo.csv"
```

## 7. Show Demo Options

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m demo.webcam_pose_anomaly --help
```

## 8. Evaluate Existing Checkpoint

Use this only to re-check metrics, not to retrain:

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m anomaly.evaluate --help
```

## 9. Reproduce Inference Check

```powershell
& "C:\Users\shrey\anaconda3\envs\pyrack_pose\python.exe" -m anomaly.test_inference_repro
```

## 10. Common Problem

If this command:

```powershell
python -c "import sys; print(sys.executable)"
```

prints this:

```text
C:\Users\shrey\AppData\Local\Programs\Python\Python313\python.exe
```

then normal `python` is pointing to the wrong interpreter. Use the full Anaconda interpreter path shown above.

