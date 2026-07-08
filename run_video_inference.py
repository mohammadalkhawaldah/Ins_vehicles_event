from __future__ import annotations

import argparse
from collections import deque
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
import io
from typing import Any

import cv2
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "weights" / "best_ins_vehicles_Ead_video_added.pt"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "predict"
DEFAULT_IMGSZ = 768
BOLD = "\033[1m"
RESET = "\033[0m"
LABEL_ALIASES = {
    "CandD": "C&D",
    "PlasticWaste": "Plastic Waste",
    "WoodWaste": "Wood Waste",
    "tire waste": "Tire Waste",
}
FAKE_GPS = "24.7136, 46.6753"


def format_waste_label(label: str) -> str:
    return LABEL_ALIASES.get(label, label)


class IncidentTracker:
    def __init__(self, confirm_frames: int, confirm_window: int, clear_frames: int) -> None:
        self.confirm_frames = confirm_frames
        self.confirm_window = confirm_window
        self.clear_frames = clear_frames
        self.current_source: str | None = None
        self.history: deque[bool] = deque(maxlen=confirm_window)
        self.event_active = False
        self.event_printed = False
        self.empty_streak = 0
        self.candidate_started_at: str | None = None
        self.candidate_first_frame_index: int | None = None
        self.candidate_confirmed_frame_index: int | None = None
        self.candidate_waste_types: set[str] = set()
        self.candidate_confidence_by_type: dict[str, float] = {}
        self.confirmed_waste_types: set[str] = set()
        self.pending_class_history: dict[str, deque[bool]] = {}

    def reset_for_source(self, source: str) -> None:
        self.current_source = source
        self.history.clear()
        self.event_active = False
        self.event_printed = False
        self.empty_streak = 0
        self.candidate_started_at = None
        self.candidate_first_frame_index = None
        self.candidate_confirmed_frame_index = None
        self.candidate_waste_types.clear()
        self.candidate_confidence_by_type.clear()
        self.confirmed_waste_types.clear()
        self.pending_class_history.clear()

    def _build_event(
        self,
        source: str,
        event_kind: str,
        event_timestamp: str | None = None,
        event_frame_index: int | None = None,
    ) -> dict:
        return {
            "event_kind": event_kind,
            "timestamp": event_timestamp or self.candidate_started_at,
            "location_gps": FAKE_GPS,
            "waste_type": sorted(self.confirmed_waste_types or self.candidate_waste_types),
            "class_confidence": {
                label: round(self.candidate_confidence_by_type[label], 3)
                for label in sorted(self.confirmed_waste_types or self.candidate_waste_types)
            },
            "violation": True,
            "source": source,
            "first_frame_index": self.candidate_first_frame_index,
            "confirmed_frame_index": event_frame_index or self.candidate_confirmed_frame_index,
        }

    def update(
        self,
        *,
        source: str,
        frame_index: int,
        waste_types: list[str],
        confidence_by_type: dict[str, float],
    ) -> dict | None:
        if self.current_source != source:
            self.reset_for_source(source)

        detected = bool(waste_types)
        self.history.append(detected)

        if detected:
            self.empty_streak = 0
            if self.candidate_started_at is None:
                self.candidate_started_at = datetime.now(timezone.utc).isoformat()
                self.candidate_first_frame_index = frame_index
            self.candidate_waste_types.update(waste_types)
            for label, confidence in confidence_by_type.items():
                previous = self.candidate_confidence_by_type.get(label, 0.0)
                self.candidate_confidence_by_type[label] = max(previous, confidence)
        else:
            self.empty_streak += 1

        if self.event_active:
            newly_confirmed = []
            seen_labels = set(waste_types)
            for label in list(self.pending_class_history):
                self.pending_class_history[label].append(label in seen_labels)
                if sum(self.pending_class_history[label]) >= self.confirm_frames:
                    newly_confirmed.append(label)
                    del self.pending_class_history[label]
                elif len(self.pending_class_history[label]) == self.confirm_window and not any(self.pending_class_history[label]):
                    del self.pending_class_history[label]

            for label in seen_labels - self.confirmed_waste_types:
                if label not in self.pending_class_history:
                    history = deque(maxlen=self.confirm_window)
                    history.append(True)
                    self.pending_class_history[label] = history
                    if self.confirm_frames == 1:
                        newly_confirmed.append(label)
                        del self.pending_class_history[label]

            if newly_confirmed:
                self.confirmed_waste_types.update(newly_confirmed)
                return self._build_event(
                    source,
                    "update",
                    event_timestamp=datetime.now(timezone.utc).isoformat(),
                    event_frame_index=frame_index,
                )

            if self.empty_streak >= self.clear_frames:
                self.history.clear()
                self.event_active = False
                self.event_printed = False
                self.empty_streak = 0
                self.candidate_started_at = None
                self.candidate_first_frame_index = None
                self.candidate_confirmed_frame_index = None
                self.candidate_waste_types.clear()
                self.candidate_confidence_by_type.clear()
                self.confirmed_waste_types.clear()
                self.pending_class_history.clear()
            return None

        if (
            not self.event_printed
            and sum(self.history) >= self.confirm_frames
            and self.candidate_started_at is not None
        ):
            self.event_active = True
            self.event_printed = True
            self.candidate_confirmed_frame_index = frame_index
            self.confirmed_waste_types = set(self.candidate_waste_types)
            self.pending_class_history.clear()
            return self._build_event(source, "start")

        if not detected and self.empty_streak >= self.clear_frames:
            self.history.clear()
            self.event_printed = False
            self.empty_streak = 0
            self.candidate_started_at = None
            self.candidate_first_frame_index = None
            self.candidate_confirmed_frame_index = None
            self.candidate_waste_types.clear()
            self.candidate_confidence_by_type.clear()
            self.confirmed_waste_types.clear()
            self.pending_class_history.clear()

        return None


def print_event(event: dict, title: str = "VIOLATION EVENT") -> None:
    waste_type = event["waste_type"]
    if isinstance(waste_type, list):
        waste_text = ", ".join(format_waste_label(item) for item in waste_type)
    else:
        waste_text = format_waste_label(str(waste_type))
    lines = [
        "",
        "=" * 78,
        title,
        f"Timestamp : {event['timestamp']}",
        f"Camera ID : {event.get('camera_id', 'camera_0')}",
        f"GPS       : {event['location_gps']}",
        f"Waste Type: {waste_text}",
        f"Violation : {event['violation']}",
        f"First Frame     : {event['first_frame_index']}",
        f"Confirmed Frame : {event['confirmed_frame_index']}",
        "=" * 78,
        "",
    ]
    print(f"{BOLD}" + "\n".join(lines) + f"{RESET}")


def show_preview(
    result,
    window_name: str,
    display_scale: float,
    show_labels: bool,
    show_conf: bool,
    line_width: int,
) -> bool:
    frame = result.plot(labels=show_labels, conf=show_conf, line_width=line_width)
    if display_scale != 1.0:
        width = max(1, int(frame.shape[1] * display_scale))
        height = max(1, int(frame.shape[0] * display_scale))
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, frame)
    key = cv2.waitKey(1) & 0xFF
    return key not in {27, ord("q")}


def show_frame_preview(
    frame,
    window_name: str,
    display_scale: float,
) -> bool:
    if display_scale != 1.0:
        width = max(1, int(frame.shape[1] * display_scale))
        height = max(1, int(frame.shape[0] * display_scale))
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, frame)
    key = cv2.waitKey(1) & 0xFF
    return key not in {27, ord("q")}


def process_detection_result(
    *,
    tracker: IncidentTracker,
    result: Any,
    frame_index: int,
    camera_id: str,
) -> dict | None:
    waste_types = []
    confidence_by_type: dict[str, float] = {}
    if len(result.boxes) > 0:
        for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            label = result.names[int(cls)]
            waste_types.append(label)
            confidence_by_type[label] = max(confidence_by_type.get(label, 0.0), float(conf))
        waste_types = sorted(set(waste_types))

    event = tracker.update(
        source=str(result.path),
        frame_index=frame_index,
        waste_types=waste_types,
        confidence_by_type=confidence_by_type,
    )
    if event is not None:
        event["camera_id"] = camera_id
    return event


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO video inference for inspection vehicle footage."
    )
    parser.add_argument(
        "--source",
        help="Path to a video file, image, folder, camera index, or stream URL.",
    )
    parser.add_argument(
        "--source0",
        help="Primary camera/video source for dual-camera mode.",
    )
    parser.add_argument(
        "--source1",
        help="Secondary camera/video source for dual-camera mode.",
    )
    parser.add_argument(
        "--camera-id",
        default="camera_0",
        help="Camera identifier used in events for single-source mode.",
    )
    parser.add_argument(
        "--camera-id0",
        default="camera_0",
        help="Camera identifier for source0 in dual-camera mode.",
    )
    parser.add_argument(
        "--camera-id1",
        default="camera_1",
        help="Camera identifier for source1 in dual-camera mode.",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained YOLO weights file.",
    )
    parser.add_argument(
        "--project",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Directory where inference runs are stored when --save is enabled.",
    )
    parser.add_argument(
        "--name",
        default="inspection_vehicles",
        help="Subdirectory name for this inference run when --save is enabled.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help="Inference image size.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help='Inference device such as "cpu", "0", or "0,1".',
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Save detections as YOLO-format text labels.",
    )
    parser.add_argument(
        "--save-conf",
        action="store_true",
        help="Include confidence values in saved labels.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save annotated inference output.",
    )
    parser.add_argument(
        "--show-labels",
        action="store_true",
        default=True,
        help="Draw class labels on saved frames.",
    )
    parser.add_argument(
        "--hide-labels",
        action="store_false",
        dest="show_labels",
        help="Hide class labels on saved frames.",
    )
    parser.add_argument(
        "--show-conf",
        action="store_true",
        default=False,
        help="Draw confidence scores on saved frames.",
    )
    parser.add_argument(
        "--hide-conf",
        action="store_false",
        dest="show_conf",
        help="Hide confidence scores on saved frames.",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=2,
        help="Bounding box line width in pixels.",
    )
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Allow writing into an existing run directory.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display inference frames in a window during processing.",
    )
    parser.add_argument(
        "--vid-stride",
        type=int,
        default=1,
        help="Process every Nth frame. Use 2 or 3 for faster video inference.",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=100,
        help="Maximum detections per frame.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=0,
        help="Torch CPU thread count. Use 0 to keep the current default.",
    )
    parser.add_argument(
        "--confirm-frames",
        type=int,
        default=30,
        help="Minimum detection-positive processed frames needed to confirm an event.",
    )
    parser.add_argument(
        "--confirm-window",
        type=int,
        default=40,
        help="Rolling processed-frame window used to confirm an event.",
    )
    parser.add_argument(
        "--clear-frames",
        type=int,
        default=10,
        help="Consecutive processed frames without detections required to close an active event.",
    )
    parser.add_argument(
        "--display-scale",
        type=float,
        default=0.6,
        help="Resize factor for the preview window. Use values below 1.0 to shrink the display.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model).expanduser().resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(args.cpu_threads)

    cv2.setUseOptimized(True)
    with redirect_stdout(io.StringIO()):
        model = YOLO(model_path)
        model.fuse()
    model.model.names = {idx: format_waste_label(name) for idx, name in model.model.names.items()}
    tracker = IncidentTracker(
        confirm_frames=args.confirm_frames,
        confirm_window=args.confirm_window,
        clear_frames=args.clear_frames,
    )
    dual_mode = bool(args.source0 and args.source1)

    if dual_mode:
        if args.save or args.save_txt or args.save_conf:
            raise ValueError("Dual-camera mode currently does not support save, save-txt, or save-conf.")

        captures = [
            (args.camera_id0, args.source0, cv2.VideoCapture(args.source0), IncidentTracker(args.confirm_frames, args.confirm_window, args.clear_frames), 0),
            (args.camera_id1, args.source1, cv2.VideoCapture(args.source1), IncidentTracker(args.confirm_frames, args.confirm_window, args.clear_frames), 0),
        ]
        try:
            for camera_id, source_name, capture, _, _ in captures:
                if not capture.isOpened():
                    raise ValueError(f"Unable to open source for {camera_id}: {source_name}")

            frame_counters = {args.camera_id0: 0, args.camera_id1: 0}
            running = True
            while running:
                batch_frames = []
                batch_meta = []
                for idx, (camera_id, source_name, capture, camera_tracker, _) in enumerate(captures):
                    for _ in range(max(1, args.vid_stride)):
                        ok, frame = capture.read()
                        if not ok:
                            running = False
                            break
                    if not running:
                        break

                    frame_counters[camera_id] += 1
                    batch_frames.append(frame)
                    batch_meta.append((camera_id, source_name, camera_tracker, frame_counters[camera_id]))

                if not running or not batch_frames:
                    break

                results = model.predict(
                    source=batch_frames,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.iou,
                    device=args.device,
                    show=False,
                    stream=False,
                    verbose=False,
                    max_det=args.max_det,
                )

                for result, (camera_id, source_name, camera_tracker, frame_index) in zip(results, batch_meta):
                    result.path = source_name
                    event = process_detection_result(
                        tracker=camera_tracker,
                        result=result,
                        frame_index=frame_index,
                        camera_id=camera_id,
                    )
                    if event is not None:
                        title = "VIOLATION EVENT" if event["event_kind"] == "start" else "VIOLATION EVENT UPDATE"
                        print_event(event, title=f"{title} [{camera_id}]")

                    if args.show:
                        plotted = result.plot(labels=args.show_labels, conf=args.show_conf, line_width=args.line_width)
                        if not show_frame_preview(plotted, f"Inspection Vehicles Detection - {camera_id}", args.display_scale):
                            running = False
                            break
                if not running:
                    break
        finally:
            for _, _, capture, _, _ in captures:
                capture.release()
            if args.show:
                cv2.destroyAllWindows()
        return

    if not args.source:
        raise ValueError("Provide --source for single-camera mode, or --source0 and --source1 for dual-camera mode.")

    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=args.project,
        name=args.name,
        save=args.save,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        show_labels=args.show_labels,
        show_conf=args.show_conf,
        line_width=args.line_width,
        exist_ok=args.exist_ok,
        show=False,
        vid_stride=args.vid_stride,
        max_det=args.max_det,
        stream_buffer=False,
        stream=True,
        verbose=False,
    )

    processed = 0
    window_name = "Inspection Vehicles Detection"
    for result in results:
        processed += 1
        event = process_detection_result(
            tracker=tracker,
            result=result,
            frame_index=processed,
            camera_id=args.camera_id,
        )
        if event is not None:
            title = "VIOLATION EVENT" if event["event_kind"] == "start" else "VIOLATION EVENT UPDATE"
            print_event(event, title=f"{title} [{args.camera_id}]")
        if args.show and not show_preview(
            result,
            window_name,
            args.display_scale,
            args.show_labels,
            args.show_conf,
            args.line_width,
        ):
            break

    if processed and args.save:
        output_dir = Path(args.project) / args.name
        print(f"Inference complete. Outputs saved to: {output_dir.resolve()}")

    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
