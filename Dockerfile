FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# Install system deps
RUN apt-get update && apt-get install -y python3 python3-pip nginx && rm -rf /var/lib/apt/lists/*

# Copy files
WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY nginx.conf /etc/nginx/nginx.conf
COPY start.sh /start.sh
RUN chmod +x /start.sh

# Expose port
EXPOSE 80

# Run entrypoint
CMD ["/start.sh"]
