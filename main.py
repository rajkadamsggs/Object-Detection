# ============================================================
# FILE: main.py
# PURPOSE: Real-Time Object Detection using YOLOv8 + OpenCV
# AUTHOR: Your Name
# ============================================================

# --- IMPORTS ---
# cv2 = OpenCV library. Used to access webcam and display video
import cv2

# YOLO = YOLOv8 model class from Ultralytics library
from ultralytics import YOLO

# time = Python's built-in time library. We use it to calculate FPS
import time


# ============================================================
# STEP 1: Load the YOLOv8 Model
# ============================================================
# 'yolov8n.pt' is the smallest/fastest YOLOv8 model (n = nano)
# If this file is not on your computer, it downloads automatically!
# Other sizes: yolov8s.pt (small), yolov8m.pt (medium), yolov8l.pt (large)
# Bigger model = more accurate but slower
model = YOLO("yolov8n.pt")

print("✅ YOLOv8 model loaded successfully!")


# ============================================================
# STEP 2: Open the Webcam
# ============================================================
# cv2.VideoCapture(0) opens your default webcam
# The number 0 means "first camera". If you have 2 cameras, try 1.
cap = cv2.VideoCapture(0)

# Check if webcam opened successfully
if not cap.isOpened():
    print("❌ Error: Cannot open webcam. Check if it's connected.")
    exit()

print("✅ Webcam opened successfully!")
print("📷 Press 'q' to quit the detection window")
print("📸 Press 's' to take a screenshot")


# ============================================================
# STEP 3: Variables for FPS Calculation
# ============================================================
# prev_time = stores the time of the PREVIOUS frame
# We compare it to current time to calculate FPS
prev_time = 0

# frame_count = counts total frames processed
frame_count = 0


# ============================================================
# STEP 4: Main Detection Loop
# ============================================================
# This loop runs FOREVER until we press 'q'
# Each time through the loop = processing one video frame
while True:

    # --- Read one frame from webcam ---
    # ret = True if frame was captured successfully, False if error
    # frame = the actual image (NumPy array of pixel values)
    ret, frame = cap.read()

    # If frame wasn't captured properly, skip to next iteration
    if not ret:
        print("❌ Error: Cannot read frame from webcam")
        break

    # --- Calculate FPS ---
    # Get current time in seconds
    current_time = time.time()

    # FPS = 1 / (time elapsed since last frame)
    # If 0.033 seconds passed, FPS = 1/0.033 = 30 FPS
    if current_time - prev_time > 0:
        fps = 1 / (current_time - prev_time)
    else:
        fps = 0

    # Update previous time for next frame's calculation
    prev_time = current_time
    frame_count += 1


    # ============================================================
    # STEP 5: Run YOLOv8 Detection on the Frame
    # ============================================================
    # model(frame) sends the image through the neural network
    # conf=0.5 means: only show detections with 50%+ confidence
    # verbose=False means: don't print detection info to terminal every frame
    results = model(frame, conf=0.5, verbose=False)

    # results is a list. results[0] contains detections for our frame.
    # .boxes contains all the bounding box information


    # ============================================================
    # STEP 6: Draw Bounding Boxes on the Frame
    # ============================================================
    # We loop through each detection found by YOLO
    for result in results:

        # result.boxes.data contains: [x1, y1, x2, y2, confidence, class_id]
        # x1,y1 = top-left corner of box
        # x2,y2 = bottom-right corner of box
        boxes = result.boxes

        for box in boxes:
            # --- Extract box coordinates ---
            # .xyxy[0] gives us [x1, y1, x2, y2] as a tensor
            # .int() converts to integer pixel values
            # .tolist() converts tensor to Python list
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()

            # --- Extract confidence score ---
            # box.conf[0] gives confidence as 0.0 to 1.0
            # Multiply by 100 to get percentage (e.g., 0.92 → 92%)
            confidence = float(box.conf[0]) * 100

            # --- Extract class ID and name ---
            # box.cls[0] gives the class number (e.g., 0 = person, 2 = car)
            class_id = int(box.cls[0])

            # model.names is a dictionary: {0: 'person', 1: 'bicycle', 2: 'car', ...}
            class_name = model.names[class_id]

            # --- Draw the bounding box rectangle ---
            # cv2.rectangle(image, top-left-corner, bottom-right-corner, color, thickness)
            # Color is (Blue, Green, Red) in OpenCV — NOT (Red, Green, Blue)!
            # (0, 255, 0) = green
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # --- Create the label text ---
            # Example: "person 92.3%"
            label = f"{class_name} {confidence:.1f}%"

            # --- Draw label background (so text is readable) ---
            # First, calculate text size to draw a filled rectangle behind it
            (text_width, text_height), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,  # Font style
                0.6,                        # Font scale (size)
                2                           # Thickness
            )

            # Draw filled green rectangle as label background
            cv2.rectangle(
                frame,
                (x1, y1 - text_height - 10),  # Top-left of label background
                (x1 + text_width, y1),          # Bottom-right of label background
                (0, 255, 0),                    # Green color
                -1                              # -1 means FILLED rectangle
            )

            # --- Draw the label text ---
            # cv2.putText(image, text, position, font, scale, color, thickness)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 5),              # Position: just above the box
                cv2.FONT_HERSHEY_SIMPLEX,  # Font
                0.6,                        # Font scale
                (0, 0, 0),                 # Black text color
                2                           # Thickness
            )

    # ============================================================
    # STEP 7: Display FPS Counter on Screen
    # ============================================================
    fps_text = f"FPS: {fps:.1f}"

    # Draw FPS text in top-left corner
    # First draw black outline for readability
    cv2.putText(frame, fps_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4)
    # Then draw white text on top
    cv2.putText(frame, fps_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # ============================================================
    # STEP 8: Count and Display Detected Objects
    # ============================================================
    # Count how many objects were detected in this frame
    total_objects = sum(len(r.boxes) for r in results)
    count_text = f"Objects: {total_objects}"

    cv2.putText(frame, count_text, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4)
    cv2.putText(frame, count_text, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)  # Cyan color


    # ============================================================
    # STEP 9: Show the Final Frame in a Window
    # ============================================================
    # cv2.imshow(window_name, image)
    cv2.imshow("YOLOv8 Real-Time Detection", frame)


    # ============================================================
    # STEP 10: Handle Keyboard Input
    # ============================================================
    # cv2.waitKey(1) waits 1 millisecond for a key press
    # & 0xFF is needed on some systems to get the correct key code
    key = cv2.waitKey(1) & 0xFF

    # Press 'q' to quit
    if key == ord('q'):
        print("👋 Quitting detection...")
        break

    # Press 's' to save a screenshot
    elif key == ord('s'):
        # Create filename with timestamp to avoid overwriting
        screenshot_name = f"outputs/screenshots/screenshot_{frame_count}.jpg"
        cv2.imwrite(screenshot_name, frame)
        print(f"📸 Screenshot saved: {screenshot_name}")


# ============================================================
# STEP 11: Cleanup — Always do this at the end!
# ============================================================
# Release the webcam so other apps can use it
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()

print("✅ Detection stopped. All resources released.")