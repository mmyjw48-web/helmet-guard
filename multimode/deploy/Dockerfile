# Hugging Face Docker Space, CPU only. The build context is the folder made by:
#     python multimode/deploy/prepare_space.py --docker
FROM python:3.13-slim

# libraries OpenCV needs
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
RUN chown user:user /home/user/app

# CPU builds of PyTorch first (the default ones carry several GB of GPU libraries)
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .
USER user

# HV_SERVER=1: public website mode (tighter limits, no screen capture, no private-network streams)
ENV HV_SERVER=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

EXPOSE 7860
CMD ["python", "multimode/app.py", "--port", "7860"]
