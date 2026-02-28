import cv2
import mediapipe as mp
import numpy as np
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ##############################################################################
# #-------------------------- INITIAL SETUP & CONFIG -------------------------#
# ##############################################################################

current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'hand_landmarker.task')

if not os.path.exists(model_path):
    print(f"ERROR: Could not find '{model_path}'")
    exit()

# MediaPipe Confidence Settings
DETECTION_CONF = 0.4
PRESENCE_CONF  = 0.5
TRACKING_CONF  = 0.8 # High tracking stability to prevent finger swapping

# Initialize Detector
with open(model_path, 'rb') as f:
    model_buffer = f.read()

base_options = python.BaseOptions(model_asset_buffer=model_buffer)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=DETECTION_CONF,
    min_hand_presence_confidence=PRESENCE_CONF,
    min_tracking_confidence=TRACKING_CONF
)
detector = vision.HandLandmarker.create_from_options(options)

# ##############################################################################
# #-------------------------- CAMERA & CANVAS INIT ---------------------------#
# ##############################################################################

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

canvas = None
x_prev, y_prev = 0, 0
smooth_x, smooth_y = 0, 0
smoothing_factor = 0.5
lost_frames_count = 0
MAX_LOST_FRAMES = 5

draw_color = (0, 0, 255) # Red Ink
window_name = 'Air Writing 2.0 HD'
cv2.namedWindow(window_name)

# ##############################################################################
# #--------------------------- MAIN PROCESSING LOOP ---------------------------#
# ##############################################################################

while cap.isOpened():
    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break

    success, frame = cap.read()
    if not success: break
    
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

    # --- HAND TRACKING ---
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    is_drawing = False
    is_erasing = False

    if detection_result.hand_landmarks:
        lost_frames_count = 0
        landmarks = detection_result.hand_landmarks[0]
        
        # Landmark indices: 8=Index Tip, 12=Middle Tip, 6=Index Knuckle, 10=Middle Knuckle
        idx_tip = landmarks[8]
        mid_tip = landmarks[12]
        idx_knuckle = landmarks[6]
        mid_knuckle = landmarks[10]
        
        # --- SMOOTHING LOGIC ---
        raw_x, raw_y = int(idx_tip.x * w), int(idx_tip.y * h)
        if smooth_x == 0 and smooth_y == 0:
            smooth_x, smooth_y = raw_x, raw_y
        else:
            smooth_x = int(smoothing_factor * raw_x + (1 - smoothing_factor) * smooth_x)
            smooth_y = int(smoothing_factor * raw_y + (1 - smoothing_factor) * smooth_y)

        ix, iy = smooth_x, smooth_y
        dist = np.hypot(idx_tip.x - mid_tip.x, idx_tip.y - mid_tip.y)
        
        # --- GESTURE DETECTION ---
        is_erasing = dist < 0.035 
        is_drawing = not is_erasing and (idx_tip.y < idx_knuckle.y) and (mid_tip.y > mid_knuckle.y)

        if is_erasing:
            cv2.circle(frame, (ix, iy), 25, (255, 255, 255), 2)
            if x_prev != 0 and y_prev != 0:
                cv2.line(canvas, (x_prev, y_prev), (ix, iy), (0, 0, 0), 40)
            x_prev, y_prev = ix, iy
        elif is_drawing:
            cv2.circle(frame, (ix, iy), 8, draw_color, cv2.FILLED)
            if x_prev == 0 and y_prev == 0: x_prev, y_prev = ix, iy
            cv2.line(canvas, (x_prev, y_prev), (ix, iy), draw_color, 10)
            x_prev, y_prev = ix, iy
        else:
            x_prev, y_prev = 0, 0
            cv2.circle(frame, (ix, iy), 15, (0, 255, 0), 2)
    else:
        lost_frames_count += 1
        if lost_frames_count >= MAX_LOST_FRAMES:
            x_prev, y_prev = 0, 0
            smooth_x, smooth_y = 0, 0

    # --- CANVAS BLENDING ---
    if np.any(canvas > 0):
        canvas_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(canvas_gray, 10, 255, cv2.THRESH_BINARY_INV)
        frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        final_frame = cv2.add(frame_bg, canvas)
    else:
        final_frame = frame

    # --- UI OVERLAY ---
    header_overlay = final_frame.copy()
    cv2.rectangle(header_overlay, (0, 0), (w, 60), (0, 0, 0), -1)
    final_frame = cv2.addWeighted(header_overlay, 0.6, final_frame, 0.4, 0)

    cv2.putText(final_frame, "INDEX UP: WRITE | INDEX+MIDDLE TOUCH: ERASER", 
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(final_frame, "[C] CLEAR | [Q] QUIT", 
                (w - 280, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow(window_name, final_frame)

    # --- KEYBOARD INPUT ---
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'): 
        break
    elif key == ord('c'): 
        canvas = np.zeros((h, w, 3), np.uint8)

# ##############################################################################
# #--------------------------- CLEANUP & SHUTDOWN -----------------------------#
# ##############################################################################

cap.release()
cv2.destroyAllWindows()
print("Project exited successfully.")