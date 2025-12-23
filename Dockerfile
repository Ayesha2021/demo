FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime
WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir flask pillow numpy gunicorn

# Copy app source
COPY . .

EXPOSE 5000

CMD ["python", "ResNetDemo.py"]
