import io
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps
from scipy import ndimage

app = FastAPI(title="MNIST Digit Classifier")

# load saved cnn model
model = tf.keras.models.load_model("mnist_cnn_model.keras")


def prepare_image(raw_img):
    img = ImageOps.grayscale(raw_img)

    # flip colors if white background
    if np.mean(img) > 127:
        img = ImageOps.invert(img)

    arr = np.array(img)

    # clear outer borders
    h, w = arr.shape
    bh, bw = int(h * 0.08), int(w * 0.08)
    arr[:bh, :] = 0
    arr[-bh:, :] = 0
    arr[:, :bw] = 0
    arr[:, -bw:] = 0

    arr = np.where(arr > 100, arr, 0)

    # crop around the digit
    pts = np.argwhere(arr > 0)
    if len(pts) > 0:
        y0, x0 = pts.min(axis=0)
        y1, x1 = pts.max(axis=0) + 1
        cropped = Image.fromarray(arr[y0:y1, x0:x1])
    else:
        cropped = Image.fromarray(arr)

    # resize to 20x20 and center on 28x28 canvas
    cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)
    bg = Image.new("L", (28, 28), 0)
    x_off = (28 - cropped.width) // 2
    y_off = (28 - cropped.height) // 2
    bg.paste(cropped, (x_off, y_off))

    final_arr = np.array(bg).astype("float32") / 255.0

    # center of mass alignment
    cy, cx = ndimage.center_of_mass(final_arr)
    if not np.isnan(cy) and not np.isnan(cx):
        final_arr = ndimage.shift(
            final_arr,
            shift=[int(round(14 - cy)), int(round(14 - cx))],
            mode="constant"
        )

    return final_arr.reshape(1, 28, 28, 1)


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <html>
    <head>
        <title>Digit Predictor</title>
        <style>
            body { font-family: sans-serif; max-width: 450px; margin: 60px auto; text-align: center; }
            .box { border: 1px solid #ddd; padding: 25px; border-radius: 8px; }
            button { margin-top: 15px; padding: 8px 18px; cursor: pointer; }
            #out { margin-top: 18px; font-weight: bold; font-size: 18px; }
        </style>
    </head>
    <body>
        <div class="box">
            <h3>Digit Recognition (0-9)</h3>
            <input type="file" id="imgFile" accept="image/*"><br>
            <button onclick="sendImg()">Check Digit</button>
            <div id="out"></div>
            <p><a href="/docs">API Docs</a></p>
        </div>
        <script>
            async function sendImg() {
                const f = document.getElementById("imgFile").files[0];
                if (!f) return alert("Select an image first");
                const fd = new FormData();
                fd.append("file", f);
                document.getElementById("out").innerText = "Checking...";
                const res = await fetch("/predict", { method: "POST", body: fd });
                const data = await res.json();
                document.getElementById("out").innerText = "Result: " + data.digit + " (" + data.confidence + "%)";
            }
        </script>
    </body>
    </html>
    """


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    img = Image.open(io.BytesIO(data))
    x = prepare_image(img)

    preds = model.predict(x, verbose=0)
    digit = int(np.argmax(preds))
    conf = round(float(np.max(preds)) * 100, 2)

    return {
        "digit": digit,
        "confidence": conf
    }
