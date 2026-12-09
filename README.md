# VisionAI

A real-time computer vision assistant built with Python, OpenCV, YOLO and BLIP.

VisionAI uses your webcam to identify common objects and generate descriptions of what the camera sees. It combines object detection with image captioning to provide a better understanding of the scene.

## Features

- Live webcam capture
- Real-time object detection using YOLO11n
- Object bounding boxes and confidence scores
- Image captioning using BLIP
- Basic object and action extraction from captions
- FPS monitoring
- CPU support
- Automated tests

## Technologies

- Python
- OpenCV
- PyTorch
- Ultralytics YOLO
- Hugging Face Transformers
- BLIP image captioning

## Project Structure

```text
VisionAI/
├── camera/
│   ├── __init__.py
│   └── webcam.py
├── tests/
│   ├── __init__.py
│   ├── test_inference.py
│   └── test_object_detector.py
├── utils/
│   ├── __init__.py
│   ├── config.py
│   └── fps.py
├── vision/
│   ├── __init__.py
│   ├── inference.py
│   ├── model.py
│   └── object_detector.py
├── .gitignore
├── LICENSE
├── main.py
├── pyproject.toml
└── requirements.txt
```

## Requirements

- Python 3.10 or newer
- A webcam
- Internet connection for the initial model downloads
- At least 8 GB RAM recommended

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/visionai.git
cd visionai
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run VisionAI

```bash
python main.py
```

Press `Q` or `ESC` to close the camera window.

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Current Limitations

- YOLO11n uses the COCO dataset and supports a fixed set of object categories.
- Small or partially hidden objects may be difficult to recognize.
- Objects outside the model's training categories may be misclassified.
- Detection speed depends on your computer's hardware.
- BLIP captions are generated independently and may not always agree with YOLO detections.

## License

This project retains the original MIT license and attribution notices from the source project. See the `LICENSE` file for details.

## Acknowledgements

VisionAI builds on open-source work from the original project and uses:

- Ultralytics YOLO
- Hugging Face Transformers
- OpenCV
- PyTorch