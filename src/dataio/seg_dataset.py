import cv2
import os

video_path = "TEST_video.mp4"
out_dir = "dataset_fisheye/img1"
os.makedirs(out_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
frame_id = 1

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imwrite(os.path.join(out_dir, f"{frame_id:06d}.jpg"), frame)
    frame_id += 1

cap.release()
print("done")
