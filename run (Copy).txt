#!/bin/bash
set -e

xhost +local: >/dev/null

IMAGE_NAME=${1:-"kuavo-env:latest"}
CONTAINER_NAME="kuavo_ros_dev_container"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER_WORKSPACE_DIR="/root/kuavo_data_challenge"

echo "正在检查 Docker 镜像: $IMAGE_NAME"
if ! docker image inspect "$IMAGE_NAME" &> /dev/null; then
  echo -e "\033[31m❌ 错误: 镜像 '$IMAGE_NAME' 未找到。\033[0m"
  
fi
echo -e "\033[32m✅ 镜像存在。\033[0m"

# 精确匹配容器名
EXISTING_ID="$(docker ps -aq -f "name=^${CONTAINER_NAME}$")"

if [ -n "$EXISTING_ID" ]; then
  echo "容器 '$CONTAINER_NAME' 已存在 (ID=$EXISTING_ID)。"
  if [ -n "$(docker ps -q -f "name=^${CONTAINER_NAME}$")" ]; then
    echo "➡️  容器正在运行，直接进入..."
  else
    echo "➡️  容器已停止，正在启动..."
    docker start "$CONTAINER_NAME" >/dev/null
  fi
  docker exec -it "$CONTAINER_NAME" /bin/bash
  exit 0
fi

echo "容器 '$CONTAINER_NAME' 不存在，正在创建..."
docker run -it --net host --name "$CONTAINER_NAME" \
  --gpus all \
  --ipc=host \
  -v "$PROJECT_DIR:$CONTAINER_WORKSPACE_DIR" \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e ROS_MASTER_URI=http://localhost:11311 \
  "$IMAGE_NAME" \
  /bin/bash

