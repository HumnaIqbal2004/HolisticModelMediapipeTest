import csv
import numpy as np
import mediapipe as mp
import cv2
import ast

blank = cv2.imread('assets/Solid_black.png')
height, width, _ = blank.shape
font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

saved_angles = [ ]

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

    if a == None or b == None or c == None:
        return None
        
    
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    width_height = [width, height]
    width_height = np.array(width_height)

    a = a * width_height 
    b = b * width_height 
    c = c * width_height 

    arrow_one = b - a
    arrow_two = b - c


    arrow_one_length = (np.linalg.norm(arrow_one)) 
    arrow_two_length = (np.linalg.norm(arrow_two)) 
    
    dot_product = np.dot(arrow_one, arrow_two)

    if arrow_one_length == 0 or arrow_two_length == 0:
        return None

    cosine = dot_product / (arrow_one_length * arrow_two_length)
    clipped = np.clip(cosine, -1.0, 1)
    angle_rad = np.arccos(clipped)
    angle_deg = np.degrees(angle_rad)

    return angle_deg

    



with open("video_pose_data.csv", mode="r", newline="") as file:
    reader = csv.DictReader(file)

        
    for pose, row in enumerate(reader, start=1):

        frame = blank.copy()

        left_shoulder = get_point(row, 'left_shoulder')
        left_elbow = get_point(row, 'left_elbow')
        left_wrist = get_point(row, 'left_wrist')

        right_shoulder = get_point(row, 'right_shoulder')
        right_elbow = get_point(row, 'right_elbow')
        right_wrist = get_point(row, 'right_wrist')

        left_thumb_knuckle = get_point(row, 'left_thumb_knuckle')
        left_thumb_joint = get_point(row, 'left_thumb_joint')
        left_thumb = get_point(row, 'left_thumb')

        left_pointer_knuckle = get_point(row, 'left_pointer_knuckle')
        left_pointer_joint = get_point(row, 'left_pointer_joint')
        left_pointer = get_point(row, 'left_pointer')

        left_middle_knuckle = get_point(row, 'left_middle_knuckle')
        left_middle_joint = get_point(row, 'left_middle_joint')
        left_middle = get_point(row, 'left_middle')

        left_ring_knuckle = get_point(row, 'left_ring_knuckle')
        left_ring_joint = get_point(row, 'left_ring_joint')
        left_ring = get_point(row, 'left_ring')

        left_pinky_knuckle = get_point(row, 'left_pinky_knuckle')
        left_pinky_joint = get_point(row, 'left_pinky_joint')
        left_pinky = get_point(row, 'left_pinky')

        right_thumb_knuckle = get_point(row, 'right_thumb_knuckle')
        right_thumb_joint = get_point(row, 'right_thumb_joint')
        right_thumb = get_point(row, 'right_thumb')

        right_pointer_knuckle = get_point(row, 'right_pointer_knuckle')
        right_pointer_joint = get_point(row, 'right_pointer_joint')
        right_pointer = get_point(row, 'right_pointer')

        right_middle_knuckle = get_point(row, 'right_middle_knuckle')
        right_middle_joint = get_point(row, 'right_middle_joint')
        right_middle = get_point(row, 'right_middle')

        right_ring_knuckle = get_point(row, 'right_ring_knuckle')
        right_ring_joint = get_point(row, 'right_ring_joint')
        right_ring = get_point(row, 'right_ring')

        right_pinky_knuckle = get_point(row, 'right_pinky_knuckle')
        right_pinky_joint = get_point(row, 'right_pinky_joint')
        right_pinky = get_point(row, 'right_pinky')
 

        Body_drawn = [
                (get_point(row, 'left_shoulder'), get_point(row, 'right_shoulder')), #Shoulder
                (get_point(row, 'left_shoulder'), get_point(row, 'left_elbow')), (get_point(row, 'left_elbow'), get_point(row, 'left_wrist')), #left arm
                (get_point(row, 'right_shoulder'), get_point(row, 'right_elbow')), (get_point(row, 'right_elbow'), get_point(row, 'right_wrist')), #right arm

                (get_point(row, 'inner_corner_right'), get_point(row, 'center_top')), (get_point(row, 'inner_corner_right'), get_point(row, 'center_bottom')), (get_point(row, 'inner_corner_left'), get_point(row, 'center_top')), (get_point(row, 'inner_corner_left'), get_point(row, 'center_bottom')), #mouth

                (get_point(row, 'hand_wrist_L'), get_point(row, 'left_thumb_knuckle')), (get_point(row, 'hand_wrist_L'), get_point(row, 'left_pointer_knuckle')), (get_point(row, 'hand_wrist_L'), get_point(row, 'left_pinky_knuckle')), (get_point(row, 'left_pointer_knuckle'), get_point(row, 'left_pinky_knuckle')), #Left Hand
                (get_point(row, 'left_thumb_knuckle'), get_point(row, 'left_thumb_joint')), (get_point(row, 'left_thumb_joint'), get_point(row, 'left_thumb')), #Left Thumb
                (get_point(row, 'left_pointer_knuckle'), get_point(row, 'left_pointer_joint')), (get_point(row, 'left_pointer_joint'), get_point(row, 'left_pointer')), #Left Pointer
                (get_point(row, 'left_middle_knuckle'), get_point(row, 'left_middle_joint')), (get_point(row, 'left_middle_joint'), get_point(row, 'left_middle')), #left middle
                (get_point(row, 'left_ring_knuckle'), get_point(row, 'left_ring_joint')), (get_point(row, 'left_ring_joint'), get_point(row, 'left_ring')), #left ring
                (get_point(row, 'left_pinky_knuckle'), get_point(row, 'left_pinky_joint')), (get_point(row, 'left_pinky_joint'), get_point(row, 'left_pinky')), #left pinky

                (get_point(row, 'hand_wrist_R'), get_point(row, 'right_thumb_knuckle')), (get_point(row, 'hand_wrist_R'), get_point(row, 'right_pointer_knuckle')), (get_point(row, 'hand_wrist_R'), get_point(row, 'right_pinky_knuckle')), (get_point(row, 'right_pointer_knuckle'), get_point(row, 'right_pinky_knuckle')), #Right Hand
                (get_point(row, 'right_thumb_knuckle'), get_point(row, 'right_thumb_joint')), (get_point(row, 'right_thumb_joint'), get_point(row, 'right_thumb')), #right Thumb
                (get_point(row, 'right_pointer_knuckle'), get_point(row, 'right_pointer_joint')), (get_point(row, 'right_pointer_joint'), get_point(row, 'right_pointer')), #right Pointer
                (get_point(row, 'right_middle_knuckle'), get_point(row, 'right_middle_joint')), (get_point(row, 'right_middle_joint'), get_point(row, 'right_middle')), #right middle
                (get_point(row, 'right_ring_knuckle'), get_point(row, 'right_ring_joint')), (get_point(row, 'right_ring_joint'), get_point(row, 'right_ring')), #right ring
                (get_point(row, 'right_pinky_knuckle'), get_point(row, 'right_pinky_joint')), (get_point(row, 'right_pinky_joint'), get_point(row, 'right_pinky')), #right pinky
                
            ]

        

        for pt1, pt2 in Body_drawn:

            if pt1 is None or pt2 is None:
                continue
            x1, y1 = int(pt1[0] * width), int(pt1[1] * height)
            x2, y2 = int(pt2[0] * width), int(pt2[1] * height)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 191), 1)

            
        
        poses = {
        "Pose_Number": pose,
        "left_elbow": safe_round(calculate_angle(left_shoulder, left_elbow, left_wrist)),
        "right_elbow": safe_round(calculate_angle(right_shoulder, right_elbow, right_wrist)),

        "left_shoulder": safe_round(calculate_angle(right_shoulder, left_shoulder, left_elbow)),
        "right_shoulder": safe_round(calculate_angle(left_shoulder, right_shoulder, right_elbow)),

        "left_thumb_joint": safe_round(calculate_angle(left_thumb, left_thumb_joint, left_thumb_knuckle)),               
        "right_thumb_joint": safe_round(calculate_angle(right_thumb, right_thumb_joint, right_thumb_knuckle)),

        "left_pointer_joint": safe_round(calculate_angle(left_pointer, left_pointer_joint, left_pointer_knuckle)),
        "right_pointer_joint": safe_round(calculate_angle(right_pointer, right_pointer_joint, right_pointer_knuckle)),

        "left_middle_joint": safe_round(calculate_angle(left_middle, left_middle_joint, left_middle_knuckle)),
        "right_middle_joint": safe_round(calculate_angle(right_middle, right_middle_joint, right_middle_knuckle)),

        "left_ring_joint": safe_round(calculate_angle(left_ring, left_ring_joint, left_ring_knuckle)),
        "right_ring_joint": safe_round(calculate_angle(right_ring, right_ring_joint, right_ring_knuckle)),

        "left_pinky_joint": safe_round(calculate_angle(left_pinky, left_pinky_joint, left_pinky_knuckle)),
        "right_pinky_joint": safe_round(calculate_angle(right_pinky, right_pinky_joint, right_pinky_knuckle))

        }

        saved_angles.append(poses)

        """
        saved_angles["left_elbow"].append(round(calculate_angle(left_shoulder, left_elbow, left_wrist))) #left elbow angle
        
        saved_angles["left_shoulder"].append(round(calculate_angle(right_shoulder, left_shoulder, left_elbow))) #left shoulder angle

        saved_angles["right_elbow"].append(round(calculate_angle(right_shoulder, right_elbow, right_wrist))) #right elbow angle

        saved_angles["right_shoulder"].append(round(calculate_angle(left_shoulder, right_shoulder, right_elbow))) #right shoulder angle

        saved_angles["left_thumb_joint"].append(round(calculate_angle(left_thumb, left_thumb_joint, left_thumb_knuckle))) #left thumb joint

        saved_angles["right_thumb_joint"].append(round(calculate_angle(right_thumb, right_thumb_joint, right_thumb_knuckle))) #right thumb joint

        saved_angles["left_pointer_joint"].append(round(calculate_angle(left_pointer, left_pointer_joint, left_pointer_knuckle))) #left pointer joint

        saved_angles["right_pointer_joint"].append(round(calculate_angle(right_pointer, right_pointer_joint, right_pointer_knuckle))) #right pointer joint

        saved_angles["left_middle_joint"].append(round(calculate_angle(left_middle, left_middle_joint, left_middle_knuckle))) #right middle joint

        saved_angles["right_middle_joint"].append(round(calculate_angle(right_middle, right_middle_joint, right_middle_knuckle))) #right middle joint

        saved_angles["left_ring_joint"].append(round(calculate_angle(left_ring, left_ring_joint, left_ring_knuckle))) #left ring joint

        saved_angles["right_ring_joint"].append(round(calculate_angle(right_ring, right_ring_joint, right_ring_knuckle))) #right ring joint

        saved_angles["left_pinky_joint"].append(round(calculate_angle(left_pinky, left_pinky_joint, left_pinky_knuckle))) #left pinky joint

        saved_angles["right_pinky_joint"].append(round(calculate_angle(right_pinky, right_pinky_joint, right_pinky_knuckle))) #right pinky joint
        """            



        cv2.imshow("drawing", frame)



        while True:
            key = cv2.waitKey(0)
            if key == ord('q') or key == ord('d'):
                break

        if key == ord('q'):
            break

    with open("saved_angles.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=poses.keys())
        writer.writeheader()
        writer.writerows(saved_angles)

cv2.destroyAllWindows()




    
         
