FROM python:3.12.10-slim-bookworm

ENV APP_NAME=DAS-SDg2

WORKDIR /app

# Install Python dependencies
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Create data directories
RUN mkdir -p /app/data /app/processed_data

EXPOSE 8866

# Start Voilà
CMD ["voila", "--no-browser", "--ip=0.0.0.0", "--port=8866", "notebooks"]