import csv
import numpy as np
import mediapipe as mp
import cv2
import ast

blank = cv2.imread('assets/Solid_black.png')
height, width, _ = blank.shape
font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX

saved_angles = [ ]

              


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

    cosine = dot_product / (arrow_one_length * arrow_two_length)
    clipped = np.clip(cosine, -1.0, 1)
    angle_rad = np.arccos(clipped)
    angle_deg = np.degrees(angle_rad)

    return angle_deg

    



with open("video_pose_data.csv", mode="r", newline="") as file:
    reader = csv.DictReader(file)

        
    for pose, row in enumerate(reader, start=1):

        frame = blank.copy()

        left_shoulder = ast.literal_eval(row['left_shoulder'])
        left_elbow = ast.literal_eval(row['left_elbow'])
        left_wrist = ast.literal_eval(row['left_wrist'])

        right_shoulder = ast.literal_eval(row['right_shoulder'])
        right_elbow = ast.literal_eval(row['right_elbow'])
        right_wrist = ast.literal_eval(row['right_wrist'])

        left_thumb_knuckle = ast.literal_eval(row['left_thumb_knuckle'])
        left_thumb_joint = ast.literal_eval(row['left_thumb_joint'])
        left_thumb = ast.literal_eval(row['left_thumb'])

        left_pointer_knuckle = ast.literal_eval(row['left_pointer_knuckle'])
        left_pointer_joint = ast.literal_eval(row['left_pointer_joint'])
        left_pointer = ast.literal_eval(row['left_pointer'])

        left_middle_knuckle = ast.literal_eval(row['left_middle_knuckle'])
        left_middle_joint = ast.literal_eval(row['left_middle_joint'])
        left_middle = ast.literal_eval(row['left_middle'])

        left_ring_knuckle = ast.literal_eval(row['left_ring_knuckle'])
        left_ring_joint = ast.literal_eval(row['left_ring_joint'])
        left_ring = ast.literal_eval(row['left_ring'])

        left_pinky_knuckle = ast.literal_eval(row['left_pinky_knuckle'])
        left_pinky_joint = ast.literal_eval(row['left_pinky_joint'])
        left_pinky = ast.literal_eval(row['left_pinky'])

        right_thumb_knuckle = ast.literal_eval(row['right_thumb_knuckle'])
        right_thumb_joint = ast.literal_eval(row['right_thumb_joint'])
        right_thumb = ast.literal_eval(row['right_thumb'])

        right_pointer_knuckle = ast.literal_eval(row['right_pointer_knuckle'])
        right_pointer_joint = ast.literal_eval(row['right_pointer_joint'])
        right_pointer = ast.literal_eval(row['right_pointer'])

        right_middle_knuckle = ast.literal_eval(row['right_middle_knuckle'])
        right_middle_joint = ast.literal_eval(row['right_middle_joint'])
        right_middle = ast.literal_eval(row['right_middle'])

        right_ring_knuckle = ast.literal_eval(row['right_ring_knuckle'])
        right_ring_joint = ast.literal_eval(row['right_ring_joint'])
        right_ring = ast.literal_eval(row['right_ring'])

        right_pinky_knuckle = ast.literal_eval(row['right_pinky_knuckle'])
        right_pinky_joint = ast.literal_eval(row['right_pinky_joint'])
        right_pinky = ast.literal_eval(row['right_pinky'])
 

        Body_drawn = [
                (ast.literal_eval(row['left_shoulder']), ast.literal_eval(row['right_shoulder'])), #Shoulder
                (ast.literal_eval(row['left_shoulder']), ast.literal_eval(row['left_elbow'])), (ast.literal_eval(row['left_elbow']), ast.literal_eval(row['left_wrist'])), #left arm
                (ast.literal_eval(row['right_shoulder']), ast.literal_eval(row['right_elbow'])), (ast.literal_eval(row['right_elbow']), ast.literal_eval(row['right_wrist'])), #right arm

                (ast.literal_eval(row['inner_corner_right']), ast.literal_eval(row['center_top'])), (ast.literal_eval(row['inner_corner_right']), ast.literal_eval(row['center_bottom'])), (ast.literal_eval(row['inner_corner_left']), ast.literal_eval(row['center_top'])), (ast.literal_eval(row['inner_corner_left']), ast.literal_eval(row['center_bottom'])), #mouth

                (ast.literal_eval(row['hand_wrist_L']), ast.literal_eval(row['left_thumb_knuckle'])), (ast.literal_eval(row['hand_wrist_L']), ast.literal_eval(row['left_pointer_knuckle'])), (ast.literal_eval(row['hand_wrist_L']), ast.literal_eval(row['left_pinky_knuckle'])), (ast.literal_eval(row['left_pointer_knuckle']), ast.literal_eval(row['left_pinky_knuckle'])), #Left Hand
                (ast.literal_eval(row['left_thumb_knuckle']), ast.literal_eval(row['left_thumb_joint'])), (ast.literal_eval(row['left_thumb_joint']), ast.literal_eval(row['left_thumb'])), #Left Thumb
                (ast.literal_eval(row['left_pointer_knuckle']), ast.literal_eval(row['left_pointer_joint'])), (ast.literal_eval(row['left_pointer_joint']), ast.literal_eval(row['left_pointer'])), #Left Pointer
                (ast.literal_eval(row['left_middle_knuckle']), ast.literal_eval(row['left_middle_joint'])), (ast.literal_eval(row['left_middle_joint']), ast.literal_eval(row['left_middle'])), #left middle
                (ast.literal_eval(row['left_ring_knuckle']), ast.literal_eval(row['left_ring_joint'])), (ast.literal_eval(row['left_ring_joint']), ast.literal_eval(row['left_ring'])), #left ring
                (ast.literal_eval(row['left_pinky_knuckle']), ast.literal_eval(row['left_pinky_joint'])), (ast.literal_eval(row['left_pinky_joint']), ast.literal_eval(row['left_pinky'])), #left pinky

                (ast.literal_eval(row['hand_wrist_R']), ast.literal_eval(row['right_thumb_knuckle'])), (ast.literal_eval(row['hand_wrist_R']), ast.literal_eval(row['right_pointer_knuckle'])), (ast.literal_eval(row['hand_wrist_R']), ast.literal_eval(row['right_pinky_knuckle'])), (ast.literal_eval(row['right_pointer_knuckle']), ast.literal_eval(row['right_pinky_knuckle'])), #Right Hand
                (ast.literal_eval(row['right_thumb_knuckle']), ast.literal_eval(row['right_thumb_joint'])), (ast.literal_eval(row['right_thumb_joint']), ast.literal_eval(row['right_thumb'])), #right Thumb
                (ast.literal_eval(row['right_pointer_knuckle']), ast.literal_eval(row['right_pointer_joint'])), (ast.literal_eval(row['right_pointer_joint']), ast.literal_eval(row['right_pointer'])), #right Pointer
                (ast.literal_eval(row['right_middle_knuckle']), ast.literal_eval(row['right_middle_joint'])), (ast.literal_eval(row['right_middle_joint']), ast.literal_eval(row['right_middle'])), #right middle
                (ast.literal_eval(row['right_ring_knuckle']), ast.literal_eval(row['right_ring_joint'])), (ast.literal_eval(row['right_ring_joint']), ast.literal_eval(row['right_ring'])), #right ring
                (ast.literal_eval(row['right_pinky_knuckle']), ast.literal_eval(row['right_pinky_joint'])), (ast.literal_eval(row['right_pinky_joint']), ast.literal_eval(row['right_pinky'])), #right pinky
                
            ]

        

        for pt1, pt2 in Body_drawn:
            x1, y1 = int(pt1[0] * width), int(pt1[1] * height)
            x2, y2 = int(pt2[0] * width), int(pt2[1] * height)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 191), 1)

            
        
        poses = {
        "Pose_Number": pose,
        "left_elbow": round(calculate_angle(left_shoulder, left_elbow, left_wrist)),
        "right_elbow": round(calculate_angle(right_shoulder, right_elbow, right_wrist)),

        "left_shoulder": round(calculate_angle(right_shoulder, left_shoulder, left_elbow)),
        "right_shoulder": round(calculate_angle(left_shoulder, right_shoulder, right_elbow)),

        "left_thumb_joint": round(calculate_angle(left_thumb, left_thumb_joint, left_thumb_knuckle)),               
        "right_thumb_joint": round(calculate_angle(right_thumb, right_thumb_joint, right_thumb_knuckle)),

        "left_pointer_joint": round(calculate_angle(left_pointer, left_pointer_joint, left_pointer_knuckle)),
        "right_pointer_joint": round(calculate_angle(right_pointer, right_pointer_joint, right_pointer_knuckle)),

        "left_middle_joint": round(calculate_angle(left_middle, left_middle_joint, left_middle_knuckle)),
        "right_middle_joint": round(calculate_angle(right_middle, right_middle_joint, right_middle_knuckle)),

        "left_ring_joint": round(calculate_angle(left_ring, left_ring_joint, left_ring_knuckle)),
        "right_ring_joint": round(calculate_angle(right_ring, right_ring_joint, right_ring_knuckle)),

        "left_pinky_joint": round(calculate_angle(left_pinky, left_pinky_joint, left_pinky_knuckle)),
        "right_pinky_joint": round(calculate_angle(right_pinky, right_pinky_joint, right_pinky_knuckle))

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




    
         