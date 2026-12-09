VisionAI

A real-time computer vision project that uses a webcam and AI to describe what is happening in front of the camera.

I built this project using Python, OpenCV, PyTorch and the BLIP image captioning model. It captures webcam frames, sends selected frames to the model and displays the generated descriptions on the screen.

What it does

- Reads live video from a webcam.
- Generates descriptions of what the camera sees.
- Shows objects and actions mentioned in the descriptions.
- Displays the current FPS.
- Processes frames in a separate thread to keep webcam capture responsive.
- Supports both CPU and CUDA-enabled GPUs.
- Uses caption smoothing to reduce frequent changes in descriptions.

Built with

- Python
- OpenCV
- PyTorch
- Hugging Face Transformers
- BLIP
- Pillow

Getting started

You'll need Python 3.10 or newer and a working webcam.

1. Clone the repository

git clone https://github.com/rohith2325/VisionAI.git
cd VisionAI

2. Create a virtual environment

python -m venv .venv

3. Activate it

For Windows PowerShell:

.\.venv\Scripts\Activate.ps1

4. Install the required packages

pip install -r requirements.txt

5. Start the application

python main.py

The first run downloads the BLIP model, so it may take some time depending on your internet connection.

Press "Q" or "ESC" to close the application.

How it works

OpenCV continuously captures frames from the webcam. A background worker picks frames at a configured interval and passes them to the BLIP model.

The model generates a description of each selected frame. The application then extracts a few object and action keywords from that description and displays everything over the live video.

The object and action labels currently use keyword matching. They are not produced by a separate object detection or action recognition model.

Configuration

You can change some settings using environment variables.

Variable| Default
APP_CAMERA_INDEX| 0
APP_FRAME_WIDTH| 1280
APP_FRAME_HEIGHT| 720
APP_SAMPLE_INTERVAL| 750
APP_DEVICE| auto
APP_MAX_CAPTION_TOKENS| 60

For example, to use the CPU:

$env:APP_DEVICE="cpu"
python main.py

Current limitations

- Caption generation can be slow on some computers.
- The application needs webcam access.
- Object and action extraction is based on caption keywords.
- Results depend on image quality and lighting.

What's next

Some improvements I would like to work on:

- Actual object detection.
- Better action recognition.
- Image upload and analysis.
- Voice output for generated descriptions.
- A graphical interface instead of only an OpenCV window.

License

This project retains the original MIT License and copyright notice. See the "LICENSE" file and "ORIGINAL_PROJECT_ATTRIBUTION.md" for details.