# VideoMAE second-stage verifier

This directory is deliberately separate from the pose-trigger pipeline.
The first stage creates candidate clips; VideoMAE only receives finalized
clips and returns an event-level probability for human review.

## Truthful status

The two generated clips are a **demo manifest**, not a training set.  They can
verify reading, sampling and result-file output.  A model may output
`normal`/`concealment` only after it has been fine-tuned with those exact labels
on a proper retail dataset.

## 1. Create the demo manifest

From the repository root:

```powershell
$py = "C:\Users\LOQ\AppData\Local\Programs\Python\Python312\python.exe"
& $py -m videomae.build_demo_manifest `
  --positive "input\videomae_demo\positive_pocket_concealment.mp4" `
  --negative "input\videomae_demo\negative_return_to_shelf.mp4.mp4" `
  --output "videomae\demo_manifest.jsonl"
```

The negative name has two `.mp4` suffixes because that is its current local
filename. Rename it later if desired; the command above is correct now.

## 2. What the future trained model must contain

Its classifier labels must be exactly (case-insensitive):

```text
normal
concealment
```

Generic Kinetics/Action Recognition VideoMAE weights are intentionally
rejected: their labels do not mean retail concealment.

## 3. Inference after a retail checkpoint exists

```powershell
& $py -m videomae.inference `
  --events-dir "D:\PyrackOutputs\events" `
  --model "PATH_OR_HUGGINGFACE_ID_OF_RETAIL_FINETUNED_MODEL" `
  --device cpu --input-frames 16
```

Only event JSON files with `status == "complete"` are read. Each result is
saved beside the event metadata as `<event_id>.videomae.json`; the original
trigger evidence remains unchanged.

For a direct demo manifest instead of trigger output:

```powershell
& $py -m videomae.inference `
  --manifest "videomae\demo_manifest.jsonl" `
  --model "PATH_TO_RETAIL_FINETUNED_MODEL" `
  --output-dir "outputs\videomae_demo" --device cpu
```

Manifest results are grouped by the model's final `prediction` value:
`<output-dir>\concealment\` or `<output-dir>\non-concealment\`. Event-mode
results remain beside their event metadata so the existing fusion workflow
can find them.

## Next required work

1. Build a labelled retail event dataset: normal/return/trolley/inspection vs
   pocket/bag/waistband/under-clothing concealment.
2. Split by original video/camera, then fine-tune VideoMAE on a stronger GPU.
3. Evaluate precision, recall, false alerts per hour and missed concealments.
4. Add an auditable fusion policy between strict pose trigger and VideoMAE.

## MNNIT baseline dataset

The extracted `MNNIT_processed` dataset is an initial binary baseline. It has
182 original-video samples, each already represented by 16 ordered 224x224
frames, with a source-video-level `train`/`val`/`test` split. It does not
identify concealment subtype or provide the matched decoy actions required for
the final Pyrack operating envelope.

## Version compatibility

The trained `videomae_mnnit_v1` checkpoint records `transformers_version:
5.22.0` in its `config.json`. Install exactly `transformers==5.22.0` for
local inference. If model loading reports unexpected/missing VideoMAE attention
bias parameters, stop: those scores are invalid until the Transformers version
matches the checkpoint.

Audit it before training:

```powershell
& $py -m videomae.audit_mnnit `
  --data-root "data\videomae_retail\MNNIT_processed"
```

Fine-tune only on a cloud CUDA environment (for example a Kaggle/Colab GPU),
then copy the saved model folder back locally:

```powershell
& $py -m videomae.train_mnnit `
  --data-root "data\videomae_retail\MNNIT_processed" `
  --output-dir "outputs\videomae_mnnit_v1" `
  --device cuda --epochs 12 --batch-size 4
```

The saved model uses only two labels: `normal` and `concealment`. It is valid
as a baseline candidate-event verifier, not proof that all retail concealment
gestures have been covered.

## Calibrate before event inference

Choose an operating threshold on the validation split, never on the test split:

```powershell
& $py -m videomae.calibrate_threshold `
  --data-root "data\videomae_retail\MNNIT_processed" `
  --model "models\videomae_mnnit_v1-20261104T185742Z-1-001\videomae_mnnit_v1" `
  --output "outputs\videomae_mnnit_v1_calibration.json" `
  --device cpu --min-precision 0.80
```

Use the saved `recommended_concealment_threshold` with `videomae.inference`.
If no threshold meets the requested precision target, do not silently accept
the fallback: collect more matched innocent-decoy examples and retrain.

## Fuse completed event evidence for human review

First use `videomae.inference --events-dir ... --concealment-threshold 0.50`
to create a VideoMAE JSON beside every completed event. Then create a separate
human-review decision file without changing the original evidence:

```powershell
& $py -m videomae.fuse_events `
  --events-dir "D:\PyrackOutputs\events" `
  --threshold 0.50
```

Each `<event_id>.fusion.json` says either `human_review` or
`continue_monitoring`, preserving pose reasons and both model probabilities.
It never labels an event as theft.

## Render a complete demonstration video

Starting with the existing annotated session MP4 (ByteTrack ID, pose, shelf
zones and pose trigger), burn the finalized VideoMAE/fusion evidence into the
same ten-second event window:

```powershell
& $py -m videomae.render_session_review `
  --annotated-video "D:\PyrackOutputs\video_2_v2_annotated.mp4" `
  --events-dir "D:\PyrackOutputs\events" `
  --camera-id video_2 `
  --output-video "D:\PyrackOutputs\video_2_complete_pipeline_demo.mp4"
```

The output retains the first-stage visual evidence and adds `VideoMAE:
concealment`, the fusion decision and a clear human-review disclaimer.

