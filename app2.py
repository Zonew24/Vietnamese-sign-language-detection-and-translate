import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import threading
import time
from gtts import gTTS
import pygame
import uuid
import os
from PIL import ImageFont, ImageDraw, Image
import numpy as np
import google.generativeai as genai

# --- CONFIG GEMINI ---
genai.configure(api_key="AIzaSyBBJPtGHEo1sczG-yT2BvSG2L6q3qxPPro")
model = genai.GenerativeModel("models/gemini-2.5-flash")

# --- Biến ---
prev_name = ""
last_spoken_time = 0\




is_speaking = False
recent_gestures = []
FRAME_WINDOW = 30
current_word = ""
sentence = []
last_gesture_time = time.time()
display_sentence = ""  # ✅ Câu đang hiển thị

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
FONT_PATH = "DejaVuSans.ttf"  # Đặt file font này cùng thư mục với file code
FONT_SIZE = 20
TEXT_COLOR = (0, 255, 0)  # Xanh lá, dạng BGR (giống OpenCV)
def draw_vietnamese_text(frame, text, position, font_path=FONT_PATH, font_size=FONT_SIZE, color=TEXT_COLOR):
    # font_path: luôn để tên file font cùng thư mục code hoặc ghi path tuyệt đối nếu bạn để nơi khác
    frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(frame_pil)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception as e:
        print("Lỗi font:", e)
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)


def correct_and_speak(raw_sentence):
    global is_speaking, display_sentence
    recognised_words = raw_sentence.split()
    prompt = f"""
Mục tiêu:
Bạn đã phát triển một mô hình nhận diện các từ trong Ngôn ngữ Ký hiệu Việt Nam (VSL). Sau mỗi lần chạy, mô hình lưu các từ ký hiệu nhận diện được vào một danh sách. Tuy nhiên, các từ này có thể không theo đúng thứ tự. Mục tiêu của bạn là sử dụng những từ đã nhận diện để tạo thành một câu tiếng Việt rõ ràng, đúng ngữ pháp và có nghĩa. Câu kết quả cần càng đơn giản càng tốt nhưng vẫn truyền tải đúng ý nghĩa.

Hướng dẫn:
- Input: Bạn sẽ được cung cấp một danh sách Python chứa các từ ký hiệu đã nhận diện. Nội dung của danh sách này sẽ khác nhau tùy vào đầu ra của mô hình.
- Xử lý: Sắp xếp lại các từ trong danh sách để tạo thành một câu tiếng Việt đúng ngữ pháp và có nghĩa. Hãy cân nhắc ngữ cảnh và logic câu.
- Output: Chỉ xuất ra một câu tiếng Việt rõ ràng, không kèm thêm bất kỳ văn bản hay định dạng nào khác.

Yêu cầu:
- Đơn giản: Câu cần có cấu trúc và từ vựng đơn giản.
- Rõ ràng: Câu cần dễ hiểu, truyền tải ý nghĩa chính xác.
- Đúng ngữ pháp: Đảm bảo câu đúng ngữ pháp tiếng Việt.

Ví dụ:
Input: recognised_words = mèo thảm
Output: Con mèo trên tấm thảm

Dữ liệu thực tế mà bạn cần xử lý: recognised_words = {' '.join(recognised_words)}
"""

    try:
        response = model.generate_content([prompt])
        corrected = response.text.strip()
        print(f"Gemini chỉnh câu: {corrected}")

        if "không thể" in corrected.lower():
            print("⚠ Gemini không chỉnh được, đọc chính câu raw.")
            display_sentence = raw_sentence
            threading.Thread(target=speak_and_clear, args=(raw_sentence,), daemon=True).start()
        else:
            display_sentence = corrected
            threading.Thread(target=speak_and_clear, args=(corrected,), daemon=True).start()
    except Exception as e:
        print("Lỗi khi gọi Gemini:", e)
        display_sentence = raw_sentence
        threading.Thread(target=speak_and_clear, args=(raw_sentence,), daemon=True).start()

def speak_and_clear(text):
    global is_speaking, display_sentence
    speak(text)
    display_sentence = ""  # Clear sau khi đọc xong

model_path = "gesture_recognizer.task"
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.GestureRecognizerOptions(base_options=base_options, num_hands=2)
recognizer = vision.GestureRecognizer.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    loop_start = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = recognizer.recognize(mp_image)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            for landmark in hand_landmarks:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

    if result.gestures:
        name = result.gestures[0][0].category_name.strip().upper()
        score = result.gestures[0][0].score
        print(f"Nhận diện: {name} - {score * 100:.2f}%")
        recent_gestures.append(name)
    else:
        recent_gestures.append("None")

    if len(recent_gestures) > FRAME_WINDOW:
        recent_gestures.pop(0)

    if len(recent_gestures) >= 5:
        if all(g == recent_gestures[-1] for g in recent_gestures[-5:]) and recent_gestures[-1] != "None":
            confirmed = recent_gestures[-1]

            if confirmed != prev_name or (time.time() - last_spoken_time > 1.5):
                prev_name = confirmed
                last_spoken_time = time.time()
                last_gesture_time = time.time()

                # Chỉ gán vào current_word, không tự động thêm vào sentence
                if len(confirmed) == 1 and (confirmed.isalpha() or confirmed.isdigit()):
                    current_word += confirmed

                else:
                    # Nếu đang ghép chữ cái → không làm mất current_word
                    if current_word:
                        # Chờ SPACE thêm từ
                        pass
                    else:
                        current_word = confirmed  # Chỉ gán khi không ghép chữ

            recent_gestures.clear()

    display_text = ' '.join(sentence + ([current_word] if current_word else []))

    # Tạo khung text vừa chữ
    h, w = frame.shape[:2]
    text_height = 40
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, text_height), (255, 255, 255), -1)
    alpha = 0.7
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    frame = draw_vietnamese_text(frame, f"Câu: {display_text}", (10, 8), font_size=24, color=(0, 0, 0))
    if display_sentence:
        frame = draw_vietnamese_text(frame, display_sentence, (10, 50), font_size=30, color=(0, 0, 255))
    cv2.imshow("Sign Detection", frame)
    # Handle key events
    key = cv2.waitKey(1) & 0xFF
    if key == 13:  # ENTER
        if current_word:
            sentence.append(current_word)
            current_word = ""
        if sentence and not is_speaking:
            raw_sentence = ' '.join(sentence)
            threading.Thread(target=correct_and_speak, args=(raw_sentence,), daemon=True).start()
            sentence.clear()
    elif key == 8:  # BACKSPACE
        if current_word:
            current_word = current_word[:-1]
        elif sentence:
            sentence.pop()
    elif key == 32:  # SPACE
        if current_word:
            sentence.append(current_word)
            current_word = ""

    loop_end = time.time()
    time.sleep(max(0, (1/45) - (loop_end - loop_start)))

    # Thêm xử lý phím 'q' để thoát vòng lặp và đóng cửa sổ
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
