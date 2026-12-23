"""Downloads the models Mango uses into his data folder and checks each one against a known hash."""

import hashlib
import urllib.request

from mango.config import MODELS

ZOO = "https://github.com/opencv/opencv_zoo/raw/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
SPEAKER = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"

FILES = {
    ZOO
    + "face_detection_yunet/face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ZOO
    + "face_recognition_sface/face_recognition_sface_2021dec.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ZOO
    + "object_detection_nanodet/object_detection_nanodet_2022nov.onnx": "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186",
    ZOO
    + "object_detection_nanodet/nanodet.py": "5ba84922eaefdc48d0066cffdfb721d0d434c5f3b92213563161e00da26cea1b",
    KOKORO + "kokoro-v1.0.int8.onnx": "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    KOKORO + "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    SPEAKER
    + "wespeaker_en_voxceleb_resnet34.onnx": "6928c40c3b5c695352998c261cb6f2250c4e52a991e324c0f63c2e10fe7c31f8",
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    for url, expected in FILES.items():
        path = MODELS / url.rsplit("/", 1)[1]
        if path.exists() and digest(path) == expected:
            print("have", path.name)
            continue
        print("getting", path.name)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        if digest(part) != expected:
            part.unlink()
            raise SystemExit(f"{path.name} is not the file this code was written against. Nothing was kept.")
        part.replace(path)
    print("All models are in", MODELS)


if __name__ == "__main__":
    main()
