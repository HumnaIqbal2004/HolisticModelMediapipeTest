import csv
import ast
from pathlib import Path
import numpy as np
import cv2

BASE_DIR = Path(__file__).resolve().parent.parent
blank = cv2.imread(str(BASE_DIR / "assets" / "Solid_black.png"))
if blank is None:
    raise FileNotFoundError("Could not find 'assets/Solid_black.png'")

height, width, _ = blank.shape
font = cv2.FONT_HERSHEY_SIMPLEX


def get_point(row, key):
    val = row.get(key, "")
    if not val:
        return None
    return ast.literal_eval(val)


def safe_round(angle):
    if angle is None:
        return None
    return round(angle)


def calculate_angle(a, b, c):
    if a is None or b is None or c is None:
        return None

    size = np.array([width, height])
    a = np.array(a) * size
    b = np.array(b) * size
    c = np.array(c) * size

    arrow_one = b - a
    arrow_two = b - c

    arrow_one_length = np.linalg.norm(arrow_one)
    arrow_two_length = np.linalg.norm(arrow_two)
    if arrow_one_length == 0 or arrow_two_length == 0:
        return None

    dot_product = np.dot(arrow_one, arrow_two)
    cosine = dot_product / (arrow_one_length * arrow_two_length)
    clipped = np.clip(cosine, -1.0, 1.0)
    return np.degrees(np.arccos(clipped))


csv_path = BASE_DIR / "video_pose_data.csv"

with open(csv_path, mode="r", newline="") as file:
    reader = csv.DictReader(file)

    for pose, row in enumerate(reader, start=1):
        frame = blank.copy()

        # Body landmarks
        left_shoulder = get_point(row, "left_shoulder")
        left_elbow = get_point(row, "left_elbow")
        left_wrist = get_point(row, "left_wrist")
        right_shoulder = get_point(row, "right_shoulder")
        right_elbow = get_point(row, "right_elbow")
        right_wrist = get_point(row, "right_wrist")

        # Mouth landmarks
        inner_corner_right = get_point(row, "inner_corner_right")
        inner_corner_left = get_point(row, "inner_corner_left")
        center_top = get_point(row, "center_top")
        center_bottom = get_point(row, "center_bottom")

        # Left hand landmarks
        hand_wrist_L = get_point(row, "hand_wrist_L")
        left_thumb_knuckle = get_point(row, "left_thumb_knuckle")
        left_thumb_joint = get_point(row, "left_thumb_joint")
        left_thumb = get_point(row, "left_thumb")
        left_pointer_knuckle = get_point(row, "left_pointer_knuckle")
        left_pointer_joint = get_point(row, "left_pointer_joint")
        left_pointer = get_point(row, "left_pointer")
        left_middle_knuckle = get_point(row, "left_middle_knuckle")
        left_middle_joint = get_point(row, "left_middle_joint")
        left_middle = get_point(row, "left_middle")
        left_ring_knuckle = get_point(row, "left_ring_knuckle")
        left_ring_joint = get_point(row, "left_ring_joint")
        left_ring = get_point(row, "left_ring")
        left_pinky_knuckle = get_point(row, "left_pinky_knuckle")
        left_pinky_joint = get_point(row, "left_pinky_joint")
        left_pinky = get_point(row, "left_pinky")

        # Right hand landmarks
        hand_wrist_R = get_point(row, "hand_wrist_R")
        right_thumb_knuckle = get_point(row, "right_thumb_knuckle")
        right_thumb_joint = get_point(row, "right_thumb_joint")
        right_thumb = get_point(row, "right_thumb")
        right_pointer_knuckle = get_point(row, "right_pointer_knuckle")
        right_pointer_joint = get_point(row, "right_pointer_joint")
        right_pointer = get_point(row, "right_pointer")
        right_middle_knuckle = get_point(row, "right_middle_knuckle")
        right_middle_joint = get_point(row, "right_middle_joint")
        right_middle = get_point(row, "right_middle")
        right_ring_knuckle = get_point(row, "right_ring_knuckle")
        right_ring_joint = get_point(row, "right_ring_joint")
        right_ring = get_point(row, "right_ring")
        right_pinky_knuckle = get_point(row, "right_pinky_knuckle")
        right_pinky_joint = get_point(row, "right_pinky_joint")
        right_pinky = get_point(row, "right_pinky")

        Body_drawn = [
            (left_shoulder, right_shoulder),
            (left_shoulder, left_elbow), (left_elbow, left_wrist),
            (right_shoulder, right_elbow), (right_elbow, right_wrist),

            (inner_corner_right, center_top), (inner_corner_right, center_bottom),
            (inner_corner_left, center_top), (inner_corner_left, center_bottom),

            (hand_wrist_L, left_thumb_knuckle), (hand_wrist_L, left_pointer_knuckle),
            (hand_wrist_L, left_pinky_knuckle), (left_pointer_knuckle, left_pinky_knuckle),
            (left_thumb_knuckle, left_thumb_joint), (left_thumb_joint, left_thumb),
            (left_pointer_knuckle, left_pointer_joint), (left_pointer_joint, left_pointer),
            (left_middle_knuckle, left_middle_joint), (left_middle_joint, left_middle),
            (left_ring_knuckle, left_ring_joint), (left_ring_joint, left_ring),
            (left_pinky_knuckle, left_pinky_joint), (left_pinky_joint, left_pinky),

            (hand_wrist_R, right_thumb_knuckle), (hand_wrist_R, right_pointer_knuckle),
            (hand_wrist_R, right_pinky_knuckle), (right_pointer_knuckle, right_pinky_knuckle),
            (right_thumb_knuckle, right_thumb_joint), (right_thumb_joint, right_thumb),
            (right_pointer_knuckle, right_pointer_joint), (right_pointer_joint, right_pointer),
            (right_middle_knuckle, right_middle_joint), (right_middle_joint, right_middle),
            (right_ring_knuckle, right_ring_joint), (right_ring_joint, right_ring),
            (right_pinky_knuckle, right_pinky_joint), (right_pinky_joint, right_pinky),
        ]

        for pt1, pt2 in Body_drawn:
            if pt1 is None or pt2 is None:
                continue
            x1, y1 = int(pt1[0] * width), int(pt1[1] * height)
            x2, y2 = int(pt2[0] * width), int(pt2[1] * height)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 191), 1)

        angles = {
            "left_elbow": (left_elbow, safe_round(calculate_angle(left_shoulder, left_elbow, left_wrist))),
            "right_elbow": (right_elbow, safe_round(calculate_angle(right_shoulder, right_elbow, right_wrist))),
            "left_shoulder": (left_shoulder, safe_round(calculate_angle(right_shoulder, left_shoulder, left_elbow))),
            "right_shoulder": (right_shoulder, safe_round(calculate_angle(left_shoulder, right_shoulder, right_elbow))),
            "left_thumb_joint": (left_thumb_joint, safe_round(calculate_angle(left_thumb, left_thumb_joint, left_thumb_knuckle))),
            "right_thumb_joint": (right_thumb_joint, safe_round(calculate_angle(right_thumb, right_thumb_joint, right_thumb_knuckle))),
            "left_pointer_joint": (left_pointer_joint, safe_round(calculate_angle(left_pointer, left_pointer_joint, left_pointer_knuckle))),
            "right_pointer_joint": (right_pointer_joint, safe_round(calculate_angle(right_pointer, right_pointer_joint, right_pointer_knuckle))),
            "left_middle_joint": (left_middle_joint, safe_round(calculate_angle(left_middle, left_middle_joint, left_middle_knuckle))),
            "right_middle_joint": (right_middle_joint, safe_round(calculate_angle(right_middle, right_middle_joint, right_middle_knuckle))),
            "left_ring_joint": (left_ring_joint, safe_round(calculate_angle(left_ring, left_ring_joint, left_ring_knuckle))),
            "right_ring_joint": (right_ring_joint, safe_round(calculate_angle(right_ring, right_ring_joint, right_ring_knuckle))),
            "left_pinky_joint": (left_pinky_joint, safe_round(calculate_angle(left_pinky, left_pinky_joint, left_pinky_knuckle))),
            "right_pinky_joint": (right_pinky_joint, safe_round(calculate_angle(right_pinky, right_pinky_joint, right_pinky_knuckle))),
        }

        # Show major body angles directly next to each joint
        for name in ("left_elbow", "right_elbow", "left_shoulder", "right_shoulder"):
            pt, deg = angles[name]
            if pt is not None and deg is not None:
                px, py = int(pt[0] * width), int(pt[1] * height)
                cv2.putText(frame, f"{deg} deg", (px + 10, py - 10), font, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        # Show full angle summary on the top-left of the window
        frame_num = row.get("Current Frame", pose)
        cv2.putText(frame, f"Pose {pose} (Frame {frame_num})  [d: next | q: quit]", (20, 35), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        y_offset = 70
        for name, (_, deg) in angles.items():
            label = f"{name}: {deg} deg" if deg is not None else f"{name}: N/A"
            color = (191, 255, 191) if deg is not None else (130, 130, 130)
            cv2.putText(frame, label, (20, y_offset), font, 0.55, color, 1, cv2.LINE_AA)
            y_offset += 24

        cv2.imshow("drawing", frame)

        while True:
            key = cv2.waitKey(0)
            if key == ord("q") or key == ord("d"):
                break

        if key == ord("q"):
            break

cv2.destroyAllWindows()
