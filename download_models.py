import os
import urllib.request

os.makedirs("models", exist_ok=True)

MODELS = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",

    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


for filename, url in MODELS.items():

    path = os.path.join("models", filename)

    if os.path.exists(path) and os.path.getsize(path) > 100_000:
        print(f"Already downloaded: {filename}")
        continue

    print(f"Downloading {filename}...")

    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Python"}
        )

        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()

        if len(data) < 100_000:
            raise RuntimeError(
                f"Invalid or incomplete model: {filename}"
            )

        with open(path, "wb") as file:
            file.write(data)

        print(f"Downloaded successfully: {filename}")

    except Exception as error:
        raise RuntimeError(
            f"Could not download {filename}: {error}"
        )

print("All models downloaded successfully.")