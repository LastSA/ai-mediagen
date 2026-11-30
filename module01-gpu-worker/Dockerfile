
# CUDA-enabled Python/PyTorch environment
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app


RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*
    
# Install application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy our Python scripts and test inputs
COPY src/ ./src/
COPY prompts/ ./prompts/

# Start the Qwen worker when the container runs
CMD ["python", "src/qwen_worker.py"]
