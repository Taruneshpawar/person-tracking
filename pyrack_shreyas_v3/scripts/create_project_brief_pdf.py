"""Generate a polished industry-ready project briefing PDF."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, Image, KeepTogether, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "Pyrack_CCTV_Concealment_Project_Brief.pdf"
W, H = A4

NAVY = colors.HexColor("#102A43")
BLUE = colors.HexColor("#1877C9")
TEAL = colors.HexColor("#16A6A1")
GREEN = colors.HexColor("#2E9B61")
RED = colors.HexColor("#D64545")
ORANGE = colors.HexColor("#F39C3D")
PURPLE = colors.HexColor("#7057C7")
INK = colors.HexColor("#243B53")
MUTED = colors.HexColor("#627D98")
PALE = colors.HexColor("#F3F7FB")
LINE = colors.HexColor("#D9E2EC")
WHITE = colors.white


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleModern", parent=styles["Title"], fontName="Helvetica-Bold",
                          fontSize=28, leading=33, textColor=NAVY, alignment=TA_LEFT, spaceAfter=9))
styles.add(ParagraphStyle(name="Subtitle", parent=styles["Normal"], fontName="Helvetica",
                          fontSize=12.3, leading=18, textColor=MUTED, spaceAfter=16))
styles.add(ParagraphStyle(name="H1Modern", parent=styles["Heading1"], fontName="Helvetica-Bold",
                          fontSize=19, leading=24, textColor=NAVY, spaceBefore=3, spaceAfter=10))
styles.add(ParagraphStyle(name="H2Modern", parent=styles["Heading2"], fontName="Helvetica-Bold",
                          fontSize=12.7, leading=16, textColor=BLUE, spaceBefore=10, spaceAfter=6))
styles.add(ParagraphStyle(name="BodyModern", parent=styles["BodyText"], fontName="Helvetica",
                          fontSize=9.6, leading=14.2, textColor=INK, spaceAfter=7))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontName="Helvetica",
                          fontSize=7.8, leading=10.5, textColor=MUTED, spaceAfter=4))
styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontName="Helvetica-Bold",
                          fontSize=10.5, leading=15, textColor=NAVY, spaceAfter=0))
styles.add(ParagraphStyle(name="BoxLabel", parent=styles["BodyText"], fontName="Helvetica-Bold",
                          fontSize=9.2, leading=11.5, textColor=WHITE, alignment=TA_CENTER))
styles.add(ParagraphStyle(name="BoxBody", parent=styles["BodyText"], fontName="Helvetica",
                          fontSize=8.5, leading=10.5, textColor=INK, alignment=TA_CENTER))


def P(text: str, style="BodyModern") -> Paragraph:
    return Paragraph(text, styles[style])


class FlowDiagram(Flowable):
    """A modern process-flow diagram drawn natively in the PDF."""
    def __init__(self, nodes, colors_list, width=17.6 * cm, height=4.1 * cm):
        super().__init__()
        self.nodes = nodes
        self.colors = colors_list
        self.width = width
        self.height = height

    def wrap(self, avail_width, avail_height):
        return self.width, self.height

    def draw(self):
        c = self.canv
        n = len(self.nodes)
        gap = 0.17 * cm
        bw = (self.width - gap * (n - 1)) / n
        bh = 2.35 * cm
        y = (self.height - bh) / 2
        for i, (title, detail) in enumerate(self.nodes):
            x = i * (bw + gap)
            c.setFillColor(PALE)
            c.setStrokeColor(self.colors[i])
            c.setLineWidth(1.2)
            c.roundRect(x, y, bw, bh, 8, fill=1, stroke=1)
            c.setFillColor(self.colors[i])
            c.roundRect(x, y + bh - 0.63 * cm, bw, 0.63 * cm, 8, fill=1, stroke=0)
            c.rect(x, y + bh - 0.63 * cm, bw, 0.18 * cm, fill=1, stroke=0)
            c.setFillColor(WHITE)
            c.setFont("Helvetica-Bold", 8.6)
            c.drawCentredString(x + bw / 2, y + bh - 0.42 * cm, title)
            c.setFillColor(INK)
            c.setFont("Helvetica", 7.1)
            for line_i, line in enumerate(detail.split("\n")):
                c.drawCentredString(x + bw / 2, y + bh - 0.99 * cm - line_i * 0.31 * cm, line)
            if i < n - 1:
                ax = x + bw + 0.03 * cm
                ay = y + bh / 2
                c.setStrokeColor(MUTED)
                c.setFillColor(MUTED)
                c.setLineWidth(1.1)
                c.line(ax, ay, ax + gap - 0.08 * cm, ay)
                c.line(ax + gap - 0.08 * cm, ay, ax + gap - 0.22 * cm, ay + 0.10 * cm)
                c.line(ax + gap - 0.08 * cm, ay, ax + gap - 0.22 * cm, ay - 0.10 * cm)


class MindMap(Flowable):
    def __init__(self, width=17.6 * cm, height=10.0 * cm):
        super().__init__()
        self.width, self.height = width, height

    def wrap(self, avail_width, avail_height):
        return self.width, self.height

    def draw(self):
        c = self.canv
        cx, cy = self.width / 2, self.height / 2
        c.setFillColor(NAVY)
        c.roundRect(cx - 2.0 * cm, cy - 0.65 * cm, 4.0 * cm, 1.3 * cm, 14, fill=1, stroke=0)
        c.setFillColor(WHITE)
        c.setFont("Helvetica-Bold", 11)
        c.drawCentredString(cx, cy + 0.12 * cm, "PYRACK CCTV")
        c.drawCentredString(cx, cy - 0.30 * cm, "CANDIDATE REVIEW")
        branches = [
            ("Input", "CCTV / RTSP / file\nFixed camera zones", 2.2 * cm, 8.05 * cm, BLUE),
            ("Perception", "RF-DETR person detector\nByteTrack + ReID\nRTMPose COCO-17", 10.9 * cm, 8.0 * cm, TEAL),
            ("Trigger", "Shelf entry / exit\nWrist to torso or waist\nStrict ordered motion", 12.1 * cm, 3.1 * cm, ORANGE),
            ("Evidence", "5 sec pre-buffer\n5 sec post-recording\nMP4 + metadata JSON", 2.0 * cm, 2.4 * cm, PURPLE),
            ("Verification", "VideoMAE event score\nFusion policy\nHuman review only", 7.0 * cm, 0.25 * cm, GREEN),
        ]
        for title, detail, x, y, color in branches:
            bx, by, bw, bh = x, y, 4.1 * cm, 1.65 * cm
            # Connect center to nearest branch point.
            c.setStrokeColor(color)
            c.setLineWidth(1.8)
            c.line(cx, cy, bx + bw / 2, by + bh / 2)
            c.setFillColor(colors.HexColor("#F8FBFD"))
            c.setStrokeColor(color)
            c.roundRect(bx, by, bw, bh, 10, fill=1, stroke=1)
            c.setFillColor(color)
            c.setFont("Helvetica-Bold", 9.2)
            c.drawCentredString(bx + bw / 2, by + bh - 0.47 * cm, title)
            c.setFillColor(INK)
            c.setFont("Helvetica", 7.5)
            for i, line in enumerate(detail.split("\n")):
                c.drawCentredString(bx + bw / 2, by + bh - 0.90 * cm - i * 0.31 * cm, line)


def card(title, text, color=BLUE):
    table = Table([[P(title, "Callout")], [P(text, "BodyModern")]], colWidths=[17.6 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FBFD")),
        ("BOX", (0, 0), (-1, -1), 0.8, LINE),
        ("LINEBEFORE", (0, 0), (0, -1), 4, color),
        ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 9), ("BOTTOMPADDING", (0, 1), (-1, -1), 8),
    ]))
    return table


def standard_table(headers, rows, widths):
    data = [[P(header, "BoxLabel") for header in headers]]
    for row in rows:
        data.append([P(str(value), "Small") for value in row])
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#FAFCFE")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FAFCFE"), colors.HexColor("#F2F7FB")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def bullet(items):
    return [P("<b>-</b> " + item, "BodyModern") for item in items]


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, H - 1.28 * cm, W - doc.rightMargin, H - 1.28 * cm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 7.4)
    canvas.drawString(doc.leftMargin, H - 1.0 * cm, "Pyrack CCTV Concealment Candidate Detection - Project Brief")
    canvas.drawRightString(W - doc.rightMargin, 0.78 * cm, f"Page {doc.page}")
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 6.8)
    canvas.drawString(doc.leftMargin, 0.78 * cm, "Confidential project briefing - AI-assisted human review, not autonomous theft determination")
    canvas.restoreState()


def build_story():
    story = []
    # Cover
    story += [Spacer(1, 2.0 * cm), P("Pyrack CCTV Concealment", "TitleModern"),
              P("Candidate Detection Pipeline", "TitleModern"),
              P("Industry review briefing - architecture, implementation evidence, performance, operating envelope, and next steps", "Subtitle")]
    story.append(FlowDiagram(
        [("CCTV", "Video / webcam / RTSP"), ("TRACK", "Person ID + pose"),
         ("TRIGGER", "Shelf to body motion"), ("VERIFY", "10 sec clip + VideoMAE"),
         ("REVIEW", "Human confirmation")],
        [BLUE, TEAL, ORANGE, PURPLE, GREEN], height=4.8 * cm))
    story += [Spacer(1, 0.6 * cm), card("One sentence to use in the review",
        "This system does not accuse a person of theft. It finds a strict shelf-to-body movement, preserves the surrounding evidence, applies a second temporal model, and queues a candidate event for a human to verify.", GREEN),
        Spacer(1, 0.4 * cm), P("Current status: end-to-end candidate-event pipeline implemented. Accuracy improvement and hardware acceleration remain active work.", "Callout"), PageBreak()]

    # Executive summary
    story += [P("1. Executive summary", "H1Modern"),
              P("The project implements an offline CCTV pipeline for suspicious-concealment candidate detection in a retail aisle. The first stage tracks people and observes pose trajectories. The second stage uses VideoMAE to score a saved event clip. The final output is an explainable human-review candidate, not an autonomous theft decision.")]
    story.append(standard_table(["Area", "Current state", "What it proves"], [
        ("Perception", "Implemented", "People can be detected, tracked, assigned stable IDs, and posed."),
        ("Pose trigger", "Implemented", "A person can be linked to shelf interaction then wrist movement toward torso/waist."),
        ("Evidence capture", "Implemented", "A raw 5 sec before + 5 sec after event clip and metadata are saved."),
        ("VideoMAE baseline", "Implemented", "A normal vs concealment baseline was fine-tuned and integrated."),
        ("Final action", "Human review", "Only candidate events are queued. The system does not make theft determinations."),
        ("Production accuracy", "Not yet established", "Needs staged positive and matched innocent-decoy data across cameras and conditions."),
    ], [3.1 * cm, 3.2 * cm, 11.3 * cm]))
    story += [Spacer(1, 0.25 * cm), card("Honest operating statement", "The current model is a baseline. It can generate useful candidate evidence, but it is not validated for every concealment type, camera angle, occlusion, lighting condition, or innocent lookalike action.", ORANGE), PageBreak()]

    # Architecture mind map
    story += [P("2. Total architecture - mind map", "H1Modern"), P("Use this page to explain the complete system at a high level before discussing models or metrics."), MindMap(),
              P("Key design principle: the expensive temporal model does not scan every CCTV frame. The strict pose trigger selects candidate moments, which reduces compute and preserves an auditable reason for every clip.", "BodyModern"), PageBreak()]

    # Detailed architecture
    story += [P("3. Detailed runtime architecture", "H1Modern"),
              FlowDiagram([("Input", "OpenCV video source\nCCTV / file / RTSP"), ("Detection", "RF-DETR detects\npeople only"),
                           ("Tracking", "ByteTrack + OSNet\nstable person_id"), ("Pose", "RTMPose-M\n17 COCO keypoints"),
                           ("Movement", "Shelf, wrist, torso\ntrajectory state")], [BLUE, BLUE, TEAL, TEAL, ORANGE], height=4.8 * cm),
              FlowDiagram([("Trigger", "Strict ordered\nshelf-to-body rule"), ("Buffer", "5 sec previous\nraw frames"),
                           ("Event", "5 sec post-trigger\nraw MP4 + JSON"), ("VideoMAE", "16 frames\nnormal / concealment"),
                           ("Fusion", "Human-review\ncandidate JSON")], [ORANGE, PURPLE, PURPLE, GREEN, GREEN], height=4.8 * cm),
              P("Why person-focused detection: the first decision is " + "<b>where are people?</b>" + ". The system does not attempt small-product detection as the main trigger because products are small, frequently occluded, and unreliable in wide CCTV footage."),
              P("Why pose over a single image: concealment is a temporal gesture. The order of movement matters: wrist reaches shelf, exits shelf, moves to body region, and persists near a target region."), PageBreak()]

    # Every stage
    story += [P("4. Stage-by-stage implementation", "H1Modern")]
    story.append(standard_table(["Stage", "Implemented behaviour", "Output / proof"], [
        ("M1 - input", "Reads file, webcam index, or RTSP through OpenCV.", "Frame stream with source timestamps."),
        ("M2 - person detection", "RF-DETR detects people.", "Person bounding boxes and confidence."),
        ("M3 - tracking", "ByteTrack associates frames; OSNet ReID supports stable IDs.", "Persistent best-effort person_id."),
        ("M4 - pose", "RTMPose-M ONNX is run on each tracked person box.", "17 COCO joints: head, shoulders, elbows, wrists, hips, knees, etc."),
        ("M5 - motion", "Calculates wrist distances and states relative to shelf/body regions.", "ENTERED_SHELF, HAND_IN_SHELF, EXITED_SHELF, approach evidence."),
        ("M6 - trigger", "Strict shelf-to-body trajectory state machine.", "Trigger score, reasons, rising edge."),
        ("M7 - buffer", "Timestamped rolling raw-frame buffer.", "Previous 5 seconds retained."),
        ("M8 - recording", "Writes original imagery, not annotations.", "Normally 10 sec MP4 plus metadata JSON."),
        ("M10 - VideoMAE", "Samples 16 frames uniformly from an event clip.", "Normal and concealment probabilities."),
        ("M11 - fusion", "Combines trigger evidence and VideoMAE threshold.", "human_review or continue_monitoring."),
    ], [2.25 * cm, 8.0 * cm, 7.35 * cm]))
    story += [Spacer(1, 0.2 * cm), card("Not implemented as production functionality", "Live security dashboard, automatic dispatch, autonomous theft determination, final per-gesture operating envelope, and full multi-camera validation remain outside the completed baseline.", RED), PageBreak()]

    # trigger
    story += [P("5. Suspicious movement trigger - what it actually detects", "H1Modern"),
              FlowDiagram([("1", "Wrist enters\ncalibrated shelf"), ("2", "Wrist exits\nshelf"),
                           ("3", "Wrist approaches\ntorso / waist"), ("4", "Movement persists\nnear target"),
                           ("5", "One trigger\nwith cooldown")], [BLUE, TEAL, ORANGE, ORANGE, RED], height=4.7 * cm),
              P("The rule is intentionally strict. Body proximity by itself is not enough. The system requires shelf interaction and ordered motion. Head-directed movement is treated as a possible scratch/head adjustment and cancels the relevant path."),
              standard_table(["Can currently propose", "Cannot independently prove"], [
                  ("Visible shelf -> torso/waist movement after a person interacts with the configured shelf.", "That a product was picked up, hidden in a bag, concealed under clothing, or stolen."),
                  ("Candidate event with reasons, person ID, score, timestamp and clip.", "Intent, ownership, or criminal behaviour."),
              ], [8.8 * cm, 8.8 * cm]), PageBreak()]

    # FPS
    story += [P("6. FPS and performance - answer this clearly in review", "H1Modern"),
              card("Short answer", "The input test videos are 24 FPS. The pipeline can process the native 24 FPS or be configured to analyse 5 FPS. The mentor-requested operating setting is 5 analysis FPS for lower compute, but the 10-second event clips still retain the selected raw processed frames.", BLUE),
              Spacer(1, 0.25 * cm)]
    story.append(standard_table(["Term", "Meaning", "Current project value"], [
        ("Source FPS", "Frames stored in the original input video.", "Video 2 and generated examples: 24 FPS."),
        ("Process FPS", "Frames sent through detector, tracker, pose and trigger.", "Default: native source FPS. Optional `--process-fps 5`: mentor-requested lower-cost setting."),
        ("Event clip duration", "Temporal context retained around a trigger.", "5 sec before + trigger + 5 sec after, normally about 10 sec."),
        ("VideoMAE frames", "Frames used by temporal classifier from each finished event.", "16 uniformly sampled frames."),
        ("Current local runtime", "Hardware used by installed Python environment.", "CPU only: PyTorch reports CUDA unavailable. This is the immediate speed blocker."),
    ], [3.3 * cm, 7.5 * cm, 6.8 * cm]))
    story += [P("Important trade-off: 5 FPS reduces detector and pose computation substantially, but it can miss very quick hand movement. Parameters such as shelf debounce and persistence must be validated at the chosen process FPS; they are not universally transferable from 24 FPS.", "BodyModern"),
              card("Fix applied during testing", "A floating-point sampling bug could skip frames when source FPS equalled process FPS. It was corrected: at native rate every source frame is processed; when downsampling, one stable timestamp bucket per target frame is processed.", GREEN), PageBreak()]

    # evidence output
    story += [P("7. Evidence, outputs, and explainability", "H1Modern"),
              P("Every stage intentionally creates inspectable evidence. This is critical for a human-in-the-loop security workflow."),
              standard_table(["Artifact", "Location / structure", "Why it matters"], [
                  ("Annotated session video", "D:\\PyrackOutputs\\..._annotated.mp4", "Shows shelf zones, stable ID, skeleton and first-stage alert."),
                  ("Raw event clip", "events/<camera>/person_<id>/<event>.mp4", "Original imagery is retained for temporal verification and reviewer context."),
                  ("Trigger metadata", "<event>.json", "Camera, person ID, timestamps, pose score, reasons, bbox and clip status."),
                  ("VideoMAE result", "<event>.videomae.json", "Model, input frame count, normal and concealment probabilities."),
                  ("Fusion result", "<event>.fusion.json", "Threshold, component scores, final candidate decision and pending-review state."),
                  ("Presentation video", "..._complete_pipeline_demo.mp4", "Burns final VideoMAE and human-review overlay into annotated evidence."),
              ], [3.0 * cm, 6.2 * cm, 8.4 * cm]),
              P("Clip status matters: only `status = complete` clips are sent to VideoMAE. If a source ends before the 5-second post-trigger window, its clip is honestly marked `source_ended` and excluded from normal verification."), PageBreak()]

    # MAE
    story += [P("8. VideoMAE baseline", "H1Modern"),
              P("VideoMAE is used after the pose trigger, not continuously over the whole CCTV stream. It provides second-level temporal verification over the event clip."),
              FlowDiagram([("Dataset", "MNNIT processed\nnormal vs shoplifting"), ("Training", "Google Colab\nT4 GPU"),
                           ("Checkpoint", "normal / concealment\n2-class VideoMAE"), ("Inference", "16 sampled frames\nper complete event"),
                           ("Result", "Probabilities +\nhuman-review fusion")], [BLUE, TEAL, PURPLE, ORANGE, GREEN], height=4.8 * cm)]
    story.append(standard_table(["Dataset split", "Normal", "Shoplifting", "Total"], [
        ("Train", "54", "55", "109"), ("Validation", "18", "18", "36"), ("Test", "18", "19", "37"), ("Total", "90", "92", "182"),
    ], [4.4 * cm, 4.4 * cm, 4.4 * cm, 4.4 * cm]))
    story += [P("The MNNIT dataset was already processed into one 16-frame, 224x224 sample per original video and split at video level before extraction. This avoids direct frame leakage between train, validation and test."),
              card("Critical version control", "The checkpoint was trained with Transformers 5.22.0. Local inference was pinned to the same version after an earlier mismatch caused missing/unexpected attention weights. Predictions are only trusted when the checkpoint loads without those mismatch warnings.", ORANGE), PageBreak()]

    # Metrics
    story += [P("9. Baseline measurements and what they mean", "H1Modern")]
    story.append(standard_table(["Held-out test metric", "Value", "Meaning"], [
        ("Accuracy", "72.97%", "Correct binary decisions across 37 test clips."),
        ("Precision", "66.67%", "Of clips flagged concealment, one third were false positives."),
        ("Recall", "94.74%", "18 of 19 concealment clips were found; 1 was missed."),
        ("F1", "78.26%", "Balance of precision and recall for this baseline."),
        ("False positives", "9", "9 normal test clips were incorrectly flagged."),
        ("False negatives", "1", "1 shoplifting test clip was missed."),
    ], [4.3 * cm, 3.0 * cm, 10.3 * cm]))
    story += [Spacer(1, 0.25 * cm), P("Validation calibration selected a 0.50 concealment threshold to target 80% validation precision: 16 true positives, 4 false positives, 2 false negatives from 36 validation clips. This threshold is a baseline candidate-review operating point, not a universal truth."),
              card("Observed failure case", "The generated return-to-shelf negative clip was scored 57.22% concealment. This is a useful result: it demonstrates why generic normal-vs-shoplifting data is insufficient and why matched innocent decoy actions must be added before claiming field accuracy.", RED), PageBreak()]

    # example evidence
    story += [P("10. Demonstrated end-to-end event", "H1Modern"),
              P("A completed saved event from Video 2 was passed through the second-stage model and fusion policy."),
              standard_table(["Evidence item", "Recorded value"], [
                  ("Camera / person", "video_2 / person_1"),
                  ("Pose trigger", "Strict shelf-to-waist / torso trajectory with recorded reasons"),
                  ("Clip", "Complete 10-second raw event MP4"),
                  ("VideoMAE concealment probability", "55.38%"),
                  ("Calibrated baseline threshold", "50.00%"),
                  ("Fusion decision", "human_review"),
                  ("Meaning", "Candidate evidence for a reviewer; not confirmation of theft"),
              ], [6.0 * cm, 11.6 * cm])]
    preview = ROOT / "rtmpose_test_output.jpg"
    if preview.is_file():
        story += [Spacer(1, 0.3 * cm), P("Pose model visual check", "H2Modern"),
                  Image(str(preview), width=10.0 * cm, height=5.63 * cm),
                  P("Illustrative RTMPose output used in the project. Production/session annotations additionally show person IDs, shelves and alert states.", "Small")]
    story += [PageBreak()]

    # limitations
    story += [P("11. Limitations and risk controls", "H1Modern"),
              P("These limits should be stated proactively in an industry discussion. They are design constraints, not hidden issues.")]
    story.append(standard_table(["Risk / limit", "Current control", "Remaining action"], [
        ("False alerts from normal actions", "Strict ordered pose trigger plus VideoMAE second stage.", "Add matched decoys and retrain; calibrate threshold to review capacity."),
        ("Bag or under-clothing concealment", "VideoMAE may add temporal evidence.", "Add gesture-specific staged clips; eventually add bag/hand-object interaction cues."),
        ("Camera geometry changes", "Shelf zones are stored per camera/resolution.", "Recalibrate every changed fixed-camera view."),
        ("Occlusion / crowding", "ByteTrack + ReID are best effort only.", "Evaluate multi-person scenes and identity-switch cases."),
        ("Fast movement", "Native FPS remains available.", "Validate 5 FPS against misses before making it the operating setting."),
        ("Model bias / sensitive outcomes", "Human-review candidate output only.", "No autonomous escalation; maintain reviewer feedback labels."),
        ("Local compute", "Training ran on Colab T4.", "Install CUDA-enabled PyTorch or use cloud GPU for heavier local tests."),
    ], [4.2 * cm, 6.5 * cm, 6.9 * cm]))
    story += [Spacer(1, 0.25 * cm), card("Correct wording", "Say: 'AI-assisted suspicious concealment event for human verification.' Do not say: 'the system detected theft' or 'the person is stealing.'", RED), PageBreak()]

    # status
    story += [P("12. Completion status and remaining roadmap", "H1Modern")]
    story.append(standard_table(["Work package", "Status", "Next action"], [
        ("CCTV to pose trigger", "Complete baseline", "Run regression checks after sampling fix."),
        ("Rolling buffer and event storage", "Complete", "Maintain raw clips and metadata contracts."),
        ("VideoMAE baseline and fusion", "Complete baseline", "Use only as candidate-review evidence."),
        ("Positive generated video full rerun", "In progress", "Rerun after frame-sampling fix; expect roughly 480 frames at 24 FPS."),
        ("Negative generated video full rerun", "Remaining", "Demonstrate and label return-to-shelf false-positive behaviour."),
        ("Gesture-specific dataset", "Remaining", "Collect pocket, bag, waistband, under-clothing plus matched decoy clips."),
        ("Retraining and operating envelope", "Remaining", "Measure per gesture, distance, angle, lighting and occlusion."),
        ("Dashboard / live deployment", "Remaining", "Connect final review decisions after validation."),
    ], [5.2 * cm, 3.5 * cm, 8.9 * cm]))
    story += [Spacer(1, 0.25 * cm), card("Completion estimate", "Approximately 75% of the demonstration pipeline is complete: end-to-end candidate generation, recording, VideoMAE baseline and fusion work. The remaining 25% is primarily data quality, false-positive reduction, rigorous validation, performance acceleration and dashboard/live integration.", GREEN), PageBreak()]

    # reviewer cheat sheet
    story += [P("13. Reviewer cheat sheet - questions and answers", "H1Modern")]
    qa = [
        ("What FPS are you using?", "The source test videos are 24 FPS. The pipeline supports native 24 FPS or 5 process FPS. We use 5 FPS as the lower-cost mentor-requested mode, but validate it because fast actions can be missed."),
        ("Does it detect theft?", "No. It surfaces candidate concealment moments for a human reviewer. It cannot establish intent, ownership or theft."),
        ("Why not run VideoMAE on every frame?", "The pose trigger selects a short candidate clip first. This reduces cost and makes every VideoMAE call explainable."),
        ("What happens when a trigger occurs?", "The system saves 5 seconds before and 5 seconds after, then stores raw MP4, trigger metadata, VideoMAE score and fusion decision."),
        ("How accurate is it?", "The current MNNIT baseline achieved 72.97% accuracy, 66.67% precision, 94.74% recall and 78.26% F1 on 37 held-out clips. This is a baseline, not final field accuracy."),
        ("What is the biggest weakness?", "False positives from innocent actions. A return-to-shelf clip was incorrectly flagged, so we need matched staged decoy data and retraining."),
        ("Why is local processing slow?", "The installed PyTorch is CPU-only even though the laptop has an NVIDIA GPU. Detection, pose and VideoMAE are therefore using the CPU; cloud T4 was used for training."),
    ]
    for q, a in qa:
        story.append(KeepTogether([P(q, "H2Modern"), P(a, "BodyModern")]))
    story += [Spacer(1, 0.3 * cm), card("Final message", "The project has a working technical foundation and demonstrable evidence trail. The responsible next milestone is not stronger claims; it is better balanced gesture data, lower false-alert rates and a measured operating envelope for human review.", GREEN)]
    return story


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=1.55 * cm, rightMargin=1.55 * cm,
                          topMargin=1.65 * cm, bottomMargin=1.45 * cm)
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=header_footer)])
    doc.build(build_story())
    print(OUTPUT)


if __name__ == "__main__":
    main()
