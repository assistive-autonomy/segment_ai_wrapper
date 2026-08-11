ARG ROS_BASE_IMAGE=offline-adas-ros-jazzy:local
FROM ${ROS_BASE_IMAGE}

USER root

# Keep the Segments SDK isolated from the ROS image's system Python packages.
# --system-site-packages still exposes rclpy, rosbag2_py, and generated messages.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv --system-site-packages /opt/segments-venv \
    && /opt/segments-venv/bin/python -m pip install --no-cache-dir --upgrade pip \
    && /opt/segments-venv/bin/python -m pip install --no-cache-dir \
        "numpy<2" \
        "PyYAML>=6,<7" \
        "segments-ai==1.28.0"

ENV PATH="/opt/segments-venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace
