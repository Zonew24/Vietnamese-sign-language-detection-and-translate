import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import threading
import time
from gtts import gTTS
import pygame
pygame.init()
import uuid
import os
from collections import Counter
from PIL import ImageFont, ImageDraw, Image
import numpy as np

# === Cấu hình font Unicode để vẽ tiếng Việt ===
FONT_PATH = "DejaVuSans.ttf"  # Đặt file font này cùng thư mục với file code
FONT_SIZE = 40
TEXT_COLOR = (0, 255, 0)  # Xanh lá, dạng BGR (giống OpenCV)

def draw_text_vietnamese(img_cv2, text, position, font_path=FONT_PATH, font_size=FONT_SIZE, color=TEXT_COLOR):
    # Vẽ chữ tiếng Việt lên ảnh OpenCV
    img_pil = Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except OSError:
        print(f"Không tìm thấy font: {font_path}. Đảm bảo font có trong thư mục.")
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color[::-1])  # color[::-1] vì PIL dùng RGB
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# Biến toàn cục
prev_name = ""
last_spoken_time = 0
is_speaking = False
recent_gestures = []
FRAME_WINDOW = 30  # Số frame tích lũy

def speak(text):
    global is_speaking
    is_speaking = True
    try:
        tts = gTTS(text=text.strip(), lang='vi')
        filename = f"temp_{uuid.uuid4().hex}.mp3"
        tts.save(filename)
        pygame.mixer.init()
        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        pygame.mixer.quit()
        os.remove(filename)
    except Exception as e:
        print("Lỗi đọc:", e)
    is_speaking = False

# Khởi tạo MediaPipe Gesture Recognizer
model_path = "gesture_recognizer.task"
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.GestureRecognizerOptions(base_options=base_options)
recognizer = vision.GestureRecognizer.create_from_options(options)

# Mở webcam
cap = cv2.VideoCapture(0)

confirmed_name = ""

while True:
    loop_start = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = recognizer.recognize(mp_image)

    if result.gestures:
        name = result.gestures[0][0].category_name.strip()
        recent_gestures.append(name)
    else:
        recent_gestures.append("None")

    if len(recent_gestures) > FRAME_WINDOW:
        recent_gestures.pop(0)

    should_process = False

    # Ưu tiên xử lý nếu 3 frame liên tiếp giống nhau và khác None
    if len(recent_gestures) >= 3:
        if recent_gestures[-1] == recent_gestures[-2] == recent_gestures[-3] and recent_gestures[-1] != "None":
            should_process = True
            most_common = recent_gestures[-1]

    if should_process:
        current_time = time.time()
        if (most_common != prev_name or (current_time - last_spoken_time) > 3) and not is_speaking:
            threading.Thread(target=speak, args=(most_common,), daemon=True).start()
            prev_name = most_common
            last_spoken_time = current_time
            confirmed_name = most_common
        recent_gestures.clear()

    # Hiển thị chữ tiếng Việt đã xác nhận
    if confirmed_name:
        frame = draw_text_vietnamese(frame, confirmed_name, (20, 20), font_path=FONT_PATH, font_size=FONT_SIZE, color=TEXT_COLOR)

    cv2.imshow("Sign Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Giới hạn ~45 FPS
    loop_end = time.time()
    sleep_time = max(0, (1/45) - (loop_end - loop_start))
    time.sleep(sleep_time)

cap.release()
cv2.destroyAllWindows()
