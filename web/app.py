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
from flask import Flask, render_template, request, jsonify
import base64

# --- CONFIG GEMINI ---
genai.configure(api_key="AIzaSyDmd9f_Jy1j8UJM_yUf50I52JSc7PEgf0Y")
model = genai.GenerativeModel("models/gemini-1.5-flash")

app = Flask(__name__)

# --- Biến ---
prev_name = ""
last_spoken_time = 0
is_speaking = False
recent_gestures = []
FRAME_WINDOW = 30
current_word = ""
sentence = []
last_gesture_time = time.time()
display_sentence = ""

FONT_PATH = "DejaVuSans.ttf"
FONT_SIZE = 20
TEXT_COLOR = (0, 255, 0)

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

def draw_vietnamese_text(frame, text, position, font_path=FONT_PATH, font_size=FONT_SIZE, color=TEXT_COLOR):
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
- Xử lý: Sắp xếp lại các từ trong danh sách để tạo thành một câu tiếng Việt đúng ngữ pháp và có nghĩa. Hãy cân nhắc ngữ cảnh và logic câu. Nếu là tiếng Anh thì cần chuyển sang tiếng Việt.
- Output: Chỉ xuất ra một câu tiếng Việt rõ ràng, không kèm thêm bất kỳ văn bản hay định dạng nào khác. Nếu không thể tạo thành câu, hãy chỉ trả về các chữ raw mà không kèm thêm bất kỳ văn bản hay định dạng nào khác.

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

        # Thêm kiểm tra các cụm từ lỗi hoặc output không hợp lệ
        error_phrases = [
            "không thể", "cần thêm thông tin", "không cung cấp đủ ngữ cảnh",
            "không tạo được câu", "không hiểu", "error", "không rõ ràng", "không biết"
        ]
        is_error = (
            not corrected
            or any(kw in corrected.lower() for kw in error_phrases)
            or corrected == raw_sentence
        )

        if is_error:
            print("⚠ Gemini không chỉnh được, đọc chính câu raw.")
            display_sentence = raw_sentence
            threading.Thread(target=speak, args=(raw_sentence,), daemon=True).start()
        else:
            display_sentence = corrected
            threading.Thread(target=speak, args=(corrected,), daemon=True).start()
    except Exception as e:
        print("Lỗi khi gọi Gemini:", e)
        display_sentence = raw_sentence
        threading.Thread(target=speak, args=(raw_sentence,), daemon=True).start()

# Load gesture recognizer (TFLite)
model_path = "gesture_recognizer.task"
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.GestureRecognizerOptions(base_options=base_options, num_hands=2)
recognizer = vision.GestureRecognizer.create_from_options(options)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/process_frame", methods=["POST"])
def process_frame():
    global prev_name, last_spoken_time, recent_gestures, current_word, sentence, display_sentence

    data = request.get_json()
    image_data = data.get("image", None)
    submit = data.get("submit", False)
    space = data.get("space", False)
    backspace = data.get("backspace", False)

    if image_data is None:
        return jsonify({"error": "No image received"}), 400

    # Convert base64 to OpenCV image
    img_str = image_data.split(",")[1]
    nparr = np.frombuffer(base64.b64decode(img_str), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = recognizer.recognize(mp_image)

    # Vẽ landmarks
    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            for landmark in hand_landmarks:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

    # Nhận diện gesture
    name = None
    if result.gestures:
        name = result.gestures[0][0].category_name.strip().upper()
        recent_gestures.append(name)
    else:
        recent_gestures.append("None")

    if len(recent_gestures) > FRAME_WINDOW:
        recent_gestures.pop(0)

    # Xác nhận gesture ổn định liên tục 5 lần
    if len(recent_gestures) >= 5:
        if all(g == recent_gestures[-1] for g in recent_gestures[-5:]) and recent_gestures[-1] != "None":
            confirmed = recent_gestures[-1]
            if confirmed != prev_name or (time.time() - last_spoken_time > 1.5):
                prev_name = confirmed
                last_spoken_time = time.time()
                # Ghép chữ/số
                if len(confirmed) == 1 and (confirmed.isalpha() or confirmed.isdigit()):
                    current_word += confirmed
                else:
                    if current_word:
                        pass  # Chờ SPACE thêm từ
                    else:
                        current_word = confirmed
            recent_gestures.clear()

    # Xử lý SPACE
    if space:
        if current_word:
            sentence.append(current_word)
            current_word = ""
    # Xử lý BACKSPACE
    if backspace:
        if current_word:
            current_word = current_word[:-1]
        elif sentence:
            # Xóa từ cuối cùng của sentence và chuyển sang sửa tiếp
            current_word = sentence.pop()

    # Ghép câu hiện tại
    display_text = ' '.join(sentence + ([current_word] if current_word else []))
    # Overlay text lên ảnh trả về
    frame = draw_vietnamese_text(frame, f"Câu: {display_text}", (10, 8), font_size=24, color=(0, 0, 0))
    if display_sentence:
        frame = draw_vietnamese_text(frame, display_sentence, (10, 50), font_size=30, color=(0, 0, 255))

    # Nếu yêu cầu submit câu (bấm nút ở web)
    if submit and (current_word or sentence):
        if current_word:
            sentence.append(current_word)
            current_word = ""
        raw_sentence = ' '.join(sentence)
        display_sentence = ""   # Reset trước khi gọi Gemini
        threading.Thread(target=correct_and_speak, args=(raw_sentence,), daemon=True).start()
        sentence.clear()

    # Encode frame về base64 để trả về web
    _, jpeg = cv2.imencode('.jpg', frame)
    img_b64 = base64.b64encode(jpeg.tobytes()).decode('utf-8')

    return jsonify({
        "current": display_text,
        "sentence": display_sentence,
        "image": img_b64
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
