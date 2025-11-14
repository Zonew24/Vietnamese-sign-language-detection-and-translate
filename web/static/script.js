const video = document.getElementById("userCam");
const resultCanvas = document.getElementById("resultCanvas");
const sentenceText = document.getElementById("sentenceText");
const resultText = document.getElementById("resultText");
const submitBtn = document.getElementById("submitBtn");
const spaceBtn = document.getElementById("spaceBtn");
const backspaceBtn = document.getElementById("backspaceBtn");

let stream = null;
let processing = false;
let pausedAuto = false;  // <-- cờ để tạm dừng auto khi thao tác nút

navigator.mediaDevices.getUserMedia({ video: true })
    .then(s => {
        stream = s;
        video.srcObject = s;
    });

function sendFrame(submit = false, space = false, backspace = false, cb = null) {
    if (processing) return;
    processing = true;

    // Capture frame từ video
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    const imageData = canvas.toDataURL("image/jpeg");

    fetch("/process_frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageData, submit, space, backspace })
    })
    .then(res => res.json())
    .then(data => {
        sentenceText.textContent = data.current || "";
        resultText.textContent = data.sentence || "";
        if (data.image) {
            let img = new Image();
            img.onload = function() {
                resultCanvas.width = img.width;
                resultCanvas.height = img.height;
                resultCanvas.getContext("2d").drawImage(img, 0, 0);
            }
            img.src = "data:image/jpeg;base64," + data.image;
        }
    })
    .finally(() => {
        processing = false;
        if (cb) cb();
    });
}

function sendFrameLoop() {
    if (video.readyState < 2) {
        setTimeout(sendFrameLoop, 200); // Đợi video sẵn sàng
        return;
    }
    if (!pausedAuto) {
        sendFrame(false, false, false, () => setTimeout(sendFrameLoop, 0));
    } else {
        setTimeout(sendFrameLoop, 100); // Khi tạm dừng, vẫn kiểm tra lại liên tục
    }
}
sendFrameLoop();

// Gửi frame auto mỗi 0.4s chỉ để nhận diện gesture
setInterval(() => {
    if (!pausedAuto) sendFrame(false, false, false);
}, 400);

// Khi thao tác nút, tạm dừng auto -> gửi lệnh -> resume auto sau khi xong
function handleAction(submit, space, backspace) {
    pausedAuto = true;
    sendFrame(submit, space, backspace, () => {
        pausedAuto = false;
    });
}

spaceBtn.onclick = () => handleAction(false, true, false);
backspaceBtn.onclick = () => handleAction(false, false, true);
submitBtn.onclick = () => handleAction(true, false, false);
