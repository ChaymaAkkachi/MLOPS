
# 1. Base image: minimal Linux with Python 3.11 installed
FROM python:3.11-slim

# 2. Working directory inside the image
WORKDIR /app

# 3. Copy dependencies and install them
# Docker caches this layer if requirements.txt doesn't change
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the application code and trained model
COPY app.py .
COPY model/ model/

# 5. Default value: load the model from the model folder
ENV MODEL_URI=model

# 6. Document the API port (does not publish it)
EXPOSE 8000

# 7. Command executed when the container starts
# --host 0.0.0.0: makes the API accessible from outside the container
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
