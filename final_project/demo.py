"""Render pose landmarks and video-level model predictions on reviewed frames."""
import cv2
import mediapipe as mp


def render(entry, prediction, output, smoke=False):
    capture = cv2.VideoCapture(str(entry["path"]))
    writer = None
    expected = entry["end_frame_exclusive"] - entry["start_frame"]
    written = 0
    try:
        if not capture.isOpened() or expected <= 0:
            raise ValueError(f"Invalid demo input: {entry['path']}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        pose_api = mp.solutions.pose
        with pose_api.Pose(model_complexity=1) as pose:
            for frame_id in range(entry["end_frame_exclusive"]):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Unexpected end of demo input at frame {frame_id}")
                if frame_id in entry["cut_frames"]:
                    pose.reset()
                if frame_id < entry["start_frame"]:
                    continue
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f"Cannot open video writer: {output}")
                landmarks = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).pose_landmarks
                if landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(frame, landmarks, pose_api.POSE_CONNECTIONS)
                title = f"{prediction['predicted']} | model confidence {prediction['confidence']:.1%}"
                labels = (title, f"Source frame {frame_id}" + (" | SMOKE TEST MODEL" if smoke else ""))
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (20, 20, 20), -1)
                for index, label in enumerate(labels):
                    scale = min(.72, (frame.shape[1]-16) / max(1, cv2.getTextSize(label, 0, 1, 1)[0][0]))
                    cv2.putText(frame, label, (8, 23+24*index), 0, scale, (245, 245, 245), 1, cv2.LINE_AA)
                writer.write(frame)
                written += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    verification = cv2.VideoCapture(str(output))
    decoded = 0
    try:
        while verification.grab():
            decoded += 1
    finally:
        verification.release()
    if decoded != expected or written != expected:
        raise RuntimeError(f"Demo verification failed: expected {expected}, wrote {written}, decoded {decoded}")
