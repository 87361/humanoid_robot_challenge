# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This script demonstrates how to evaluate a pretrained policy from the HuggingFace Hub or from your local
training outputs directory. In the latter case, you might want to run kuavo_train/train_policy.py first.

It requires the installation of the 'gym_pusht' simulation environment. Install it by running:
```bash
pip install -e ".[pusht]"
```
"""

import subprocess
import sys
from std_srvs.srv import Trigger, TriggerRequest, TriggerResponse
from lerobot_patches import custom_patches

from pathlib import Path

from sympy import im
from dataclasses import dataclass, field
import hydra
import gymnasium as gym
import imageio
import numpy
import torch
from tqdm import tqdm

from kuavo_train.wrapper.policy.diffusion.DiffusionPolicyWrapper import CustomDiffusionPolicyWrapper
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.random_utils import set_seed

# SmolVLA support (optional)
# 注意：导入 SmolVLAPolicy 会触发 custom_patches 中的 patch 执行
# 这确保了 patch 信息在模型加载之前就显示
try:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    SMOLVLA_AVAILABLE = True
except ImportError:
    SMOLVLA_AVAILABLE = False
    print("⚠️  SmolVLA not available. Install with: pip install transformers num2words accelerate safetensors")
import datetime
import time
import numpy as np
import json
from omegaconf import DictConfig, ListConfig, OmegaConf
from torchvision.transforms.functional import to_tensor
from std_msgs.msg import Bool
import rospy
import threading
import traceback
from geometry_msgs.msg import PoseStamped
from configs.deploy.config_inference import load_inference_config
from kuavo_deploy.utils.logging_utils import setup_logger
log_model = setup_logger("model")
log_robot = setup_logger("robot")

from kuavo_deploy.kuavo_env.kuavo_sim_env.KuavoSimEnv import KuavoSimEnv
from kuavo_deploy.kuavo_env.kuavo_real_env.KuavoRealEnv import KuavoRealEnv

def pause_callback(msg):
    if msg.data:
        pause_flag.set()
    else:
        pause_flag.clear()

def stop_callback(msg):
    if msg.data:
        stop_flag.set()

pause_sub = rospy.Subscriber('/kuavo/pause_state', Bool, pause_callback, queue_size=10)
stop_sub = rospy.Subscriber('/kuavo/stop_state', Bool, stop_callback, queue_size=10)
stop_flag = threading.Event()
pause_flag = threading.Event()

def check_control_signals():
    """检查控制信号"""
    # 检查暂停状态
    while pause_flag.is_set():
        log_robot.info("🔄 机械臂运动已暂停")
        time.sleep(0.1)
        if stop_flag.is_set():
            log_robot.info("🛑 机械臂运动被停止")
            return False
    
    # 检查是否需要停止
    if stop_flag.is_set():
        log_robot.info("🛑 收到停止信号，退出机械臂运动")
        return False
        
    return True  # 正常继续
    

def img_preprocess(image, device="cpu"):
    return to_tensor(image).unsqueeze(0).to(device, non_blocking=True)

def depth_preprocess(depth, device="cpu",depth_range=[0,1000]):
    return torch.tensor(depth,dtype=torch.float32).clamp(*depth_range).unsqueeze(0).to(device, non_blocking=True)

def setup_policy(pretrained_path, policy_type, device=torch.device("cuda")):
    """
    Set up and load the policy model.
    
    Args:
        pretrained_path: Path to the checkpoint
        policy_type: Type of policy ('diffusion', 'act', or 'smolvla') - case insensitive
        device: torch device to use
        
    Returns:
        Loaded policy model and device
    """
    
    # Normalize policy_type to lowercase for case-insensitive matching
    policy_type = policy_type.lower() if policy_type else policy_type
    
    # Verify device availability before loading model
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            log_model.warning("⚠️  CUDA不可用，切换到CPU模式")
            device = torch.device("cpu")
        else:
            try:
                # Test CUDA initialization before loading model
                test_tensor = torch.zeros(1).to(device)
                del test_tensor
                torch.cuda.empty_cache()
                # CUDA 设备验证已简化，避免影响实时通讯
            except RuntimeError as e:
                log_model.error(f"❌ CUDA设备验证失败: {e}")
                log_model.warning("⚠️  切换到CPU模式")
                device = torch.device("cpu")
    
    if device.type == 'cpu':
        log_model.warning("⚠️  使用CPU进行推理，速度可能较慢")
        time.sleep(2)  
    
    # Load policy model
    # 确保路径是绝对路径字符串（from_pretrained 需要绝对路径来区分本地路径和 HuggingFace repo ID）
    pretrained_path_str = str(Path(pretrained_path).resolve())
    # 简化日志输出，避免影响实时通讯
    
    try:
        if policy_type == 'diffusion':
            policy = CustomDiffusionPolicyWrapper.from_pretrained(pretrained_path_str, strict=True)
        elif policy_type == 'act':
            policy = ACTPolicy.from_pretrained(pretrained_path_str, strict=True)
        elif policy_type == 'smolvla':
            if not SMOLVLA_AVAILABLE:
                raise ImportError(
                    "SmolVLA is not available. Please install dependencies:\n"
                    "  pip install transformers>=4.50.3 num2words>=0.5.14 accelerate>=1.7.0 safetensors>=0.4.3"
                )
            policy = SmolVLAPolicy.from_pretrained(pretrained_path_str, strict=True)
            log_model.info("✅ SmolVLA policy loaded successfully")
            
            # 确保 VLM 模型在推理前完全加载（静默初始化，避免日志干扰）
            # 通过访问模型属性来触发 VLM 的初始化
            if hasattr(policy, 'model') and hasattr(policy.model, 'vlm_with_expert'):
                # 触发 VLM 模型的初始化（访问属性会触发 __init__ 中的加载）
                _ = policy.model.vlm_with_expert
                # 进一步访问 VLM 模型以确保完全加载
                if hasattr(policy.model.vlm_with_expert, 'vlm'):
                    _ = policy.model.vlm_with_expert.vlm
                if hasattr(policy.model.vlm_with_expert, 'processor'):
                    _ = policy.model.vlm_with_expert.processor
        else:
            raise ValueError(f"Unsupported policy type: {policy_type}. Supported: 'diffusion', 'act', 'smolvla'")
        
        # Move model to device
        policy.eval()
        policy.to(device)
        policy.reset()
        
        # 简化日志输出，避免影响实时通讯
        log_model.info(f"✅ 模型加载成功 (n_obs_steps: {policy.config.n_obs_steps})")
        
    except RuntimeError as e:
        if "CUDA" in str(e) and device.type == 'cuda':
            log_model.error(f"❌ CUDA错误: {e}")
            log_model.warning("⚠️  尝试切换到CPU模式重新加载模型")
            device = torch.device("cpu")
            # Retry with CPU (使用绝对路径字符串)
            if policy_type == 'diffusion':
                policy = CustomDiffusionPolicyWrapper.from_pretrained(pretrained_path_str, strict=True)
            elif policy_type == 'act':
                policy = ACTPolicy.from_pretrained(pretrained_path_str, strict=True)
            elif policy_type == 'smolvla':
                policy = SmolVLAPolicy.from_pretrained(pretrained_path_str, strict=True)
            policy.eval()
            policy.to(device)
            policy.reset()
            log_model.warning("⚠️  模型已切换到CPU模式")
        else:
            raise
    
    return policy

success_evt = threading.Event()
def env_success_callback(msg):
    log_model.info("env_success_callback!")
    if msg.data:
        success_evt.set()

# Globals to store latest tracked positions
latest_object_position = None
latest_marker1_position = None
latest_marker2_position = None
latest_object_orientation = None

def box_grab_callback(msg):
    global latest_object_position, latest_object_orientation
    p = msg.pose.position
    latest_object_position = [p.x, p.y, p.z]
    latest_object_orientation = [msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w]

def marker1_callback(msg):
    global latest_marker1_position
    p = msg.pose.position
    latest_marker1_position = [p.x, p.y, p.z]

def marker2_callback(msg):
    global latest_marker2_position
    p = msg.pose.position
    latest_marker2_position = [p.x, p.y, p.z]

def check_rostopics(task):
    topics = {}
    if "task1" in task:
        topics.update({
            "/mujoco/box_grab/pose": "geometry_msgs/PoseStamped",
            "/mujoco/marker1/pose": "geometry_msgs/PoseStamped",
            "/mujoco/marker2/pose": "geometry_msgs/PoseStamped"
        })

    log_robot.info(f"检查ROS话题 ({len(topics)}个):")
    log_robot.info("=" * 50)
        
    available = 0
    for topic, msg_type in topics.items():
        try:
            # 动态导入消息类型
            if msg_type == "geometry_msgs/PoseStamped":
                from geometry_msgs.msg import PoseStamped
                msg_class = PoseStamped
            else:
                raise ValueError(f"Unsupported message type: {msg_type}")
            
            # 检查话题
            start_time = time.time()
            rospy.wait_for_message(topic, msg_class, timeout=1.0)
            response_time = time.time() - start_time
            
            log_robot.info(f"✅ {topic} ({response_time:.3f}s)")
            available += 1
            
        except Exception as e:
            log_robot.warning(f"❌ {topic}: {str(e)[:50]}...")
    
    log_robot.info("=" * 50)
    log_robot.info(f"结果: {available}/{len(topics)} 个话题可用")
    return available == len(topics)

def main(config_path: str, episode: int):
    # load config
    cfg = load_inference_config(config_path)
    use_delta = cfg.use_delta
    # eval_episodes = cfg.eval_episodes
    seed = cfg.seed
    start_seed = cfg.start_seed
    # Normalize policy_type to lowercase for case-insensitive matching
    policy_type = cfg.policy_type.lower() if cfg.policy_type else cfg.policy_type
    task = cfg.task
    method = cfg.method
    timestamp = cfg.timestamp
    epoch = cfg.epoch
    env_name = cfg.env_name
    depth_range = cfg.depth_range

    # 将相对路径转换为绝对路径
    # 首先尝试从配置文件路径推断项目根目录
    config_path_obj = Path(config_path).resolve()
    project_root = None
    
    # 方法1: 从配置文件路径向上查找包含 'configs' 和 'outputs' 的目录
    current = config_path_obj.parent
    while current != current.parent:  # 直到根目录
        if (current / "configs").exists() and (current / "outputs").exists():
            project_root = current
            break
        current = current.parent
    
    # 方法2: 如果找不到，尝试当前工作目录
    if project_root is None:
        cwd = Path.cwd()
        if (cwd / "configs").exists() and (cwd / "outputs").exists():
            project_root = cwd
        else:
            # 方法3: 尝试常见的项目根目录路径
            possible_roots = [
                Path("/mnt/data/kuavo/kuavo_data_challenge"),
                Path.home() / "Downloads" / "kuavo_data_challenge",
                Path.home() / "kuavo_data_challenge",
            ]
            for root in possible_roots:
                if root.exists() and (root / "configs").exists() and (root / "outputs").exists():
                    project_root = root
                    break
    
    # 如果还是找不到，使用当前工作目录（相对路径）
    if project_root is None:
        log_model.warning(f"⚠️  无法确定项目根目录，使用相对路径")
        log_model.warning(f"   配置文件路径: {config_path}")
        log_model.warning(f"   当前工作目录: {Path.cwd()}")
        pretrained_path = Path(f"outputs/train/{task}/{method}/{timestamp}/epoch{epoch}")
        output_directory = Path(f"outputs/eval/{task}/{method}/{timestamp}/epoch{epoch}")
    else:
        pretrained_path = project_root / "outputs" / "train" / task / method / timestamp / f"epoch{epoch}"
        output_directory = project_root / "outputs" / "eval" / task / method / timestamp / f"epoch{epoch}"
    
    # 确保路径是绝对路径（对于 from_pretrained 很重要）
    pretrained_path = pretrained_path.resolve()
    output_directory = output_directory.resolve()
    
    # Create a directory to store the video of the evaluation
    output_directory.mkdir(parents=True, exist_ok=True)

    # create json file
    json_file_path = output_directory / "evaluation_autotest.json"

    # set seed
    set_seed(seed=seed)

    # Select your device with CUDA availability check
    requested_device = cfg.device
    if requested_device.startswith("cuda"):
        if not torch.cuda.is_available():
            log_model.warning("⚠️  CUDA requested but not available. Switching to CPU.")
            device = torch.device("cpu")
        else:
            # Check if CUDA can be initialized properly
            try:
                # Try to initialize CUDA context early with the requested device
                device = torch.device(requested_device)
                test_tensor = torch.zeros(1).to(device)
                del test_tensor
                torch.cuda.empty_cache()
                # CUDA 设备信息已简化，避免影响实时通讯
            except RuntimeError as e:
                log_model.error(f"❌ CUDA初始化失败: {e}")
                log_model.warning("⚠️  切换到CPU模式")
                device = torch.device("cpu")
    else:
        device = torch.device(requested_device)

    policy = setup_policy(pretrained_path, policy_type, device)

    # Initialize evaluation environment to render two observation types:
    # an image of the scene and state/position of the agent.
    max_episode_steps = cfg.max_episode_steps
    env = gym.make(
        env_name,
        max_episode_steps=max_episode_steps,
        config_path=config_path,
    )

    rospy.Subscriber("/simulator/success", Bool, env_success_callback)
    start_service = rospy.ServiceProxy('/simulator/start', Trigger)
    if "task1" in task:
        rospy.Subscriber("/mujoco/box_grab/pose", PoseStamped, box_grab_callback)
        rospy.Subscriber("/mujoco/marker1/pose", PoseStamped, marker1_callback)
        rospy.Subscriber("/mujoco/marker2/pose", PoseStamped, marker2_callback)
    
    check_rostopics(task)

    episode_record = {
        "episode_index": episode,
        "marker1_position": latest_marker1_position,
        "marker2_position": latest_marker2_position,
        "timestamp": datetime.datetime.now().isoformat(),
    }

    # We can verify that the shapes of the features expected by the policy match the ones from the observations
    # produced by the environment
    log_model.info(f"policy.config.input_features: {policy.config.input_features}")
    log_robot.info(f"env.observation_space: {env.observation_space}")

    # Similarly, we can check that the actions produced by the policy will match the actions expected by the
    # environment
    log_model.info(f"policy.config.output_features: {policy.config.output_features}")
    log_robot.info(f"env.action_space: {env.action_space}")

    # Reset the policy and environments to prepare for rollout
    policy.reset()
    numpy_observation, info = env.reset(seed=seed)
    start_service(TriggerRequest())

    # Prepare to collect every rewards and all the frames of the episode,
    # from initial state to final state.
    rewards = []
    # Render frame of the initial state
    # frames.append(env.render())
    cam_keys = [k for k in numpy_observation.keys() if "images" in k or "depth" in k]
    frame_map = {k: [] for k in cam_keys}

    steps_records = []

    # 获取推理频率配置，用于控制推理速度（在推理循环开始前获取，避免影响启动）
    ros_rate = env.ros_rate if hasattr(env, 'ros_rate') else 10  # 默认10Hz
    step_interval = 1.0 / ros_rate  # 每个step应该间隔的时间（秒）
    log_model.info(f"推理频率设置为: {ros_rate} Hz (每步间隔: {step_interval:.3f}s)")

    step = 0
    done = False
    while not done:
        # log_robot.info(f"random: {np.random.random()}")
        # --- Pause support: block here if pause_flag is set ---
        if not check_control_signals():
            log_robot.info("🛑 收到停止信号，退出机械臂运动")
            sys.exit(1)
        
        start_time = time.time()
        # Prepare observation for the policy running in Pytorch

        observation = {}
        
        # SmolVLA requires task description
        if policy_type.lower() == 'smolvla':
            if hasattr(cfg, 'task_description') and cfg.task_description:
                observation['task'] = cfg.task_description
            else:
                # Default task description if not provided
                observation['task'] = f"Perform {task} task"
        
        for k,v in numpy_observation.items():
            if "images" in k:
                observation[k] = img_preprocess(v, device=device)
            elif "state" in k:
                observation[k] = torch.from_numpy(v).float().unsqueeze(0).to(device, non_blocking=True)
            elif "depth" in k:
                # SmolVLA does not support depth data, skip it
                if policy_type.lower() != 'smolvla':
                    observation[k] = depth_preprocess(v, device=device, depth_range=depth_range)

        with torch.inference_mode():
            action = policy.select_action(observation)
        numpy_action = action.squeeze(0).cpu().numpy()
        log_model.debug(f"numpy_action: {numpy_action}")

        # Clip the action to the action space limits
        if use_delta:
            if env.real:
                if env.which_arm == "both":
                    for i in [(0, 7), (8, 15)]:
                        numpy_action[i[0]:i[1]] = np.clip(numpy_action[i[0]:i[1]], -0.05, 0.05) + env.start_state[i[0]:i[1]]
                    env.start_state = np.concatenate([
                        np.clip(numpy_action[0:7], env.action_space.low[0:7], env.action_space.high[0:7]),
                        np.clip(numpy_action[8:15], env.action_space.low[8:15], env.action_space.high[8:15])
                    ])
                else:
                    numpy_action[:7] = np.clip(numpy_action[:7], -0.05, 0.05) + env.start_state[:7]
                    env.start_state = np.clip(numpy_action[:7], env.action_space.low[:7], env.action_space.high[:7])
            else:
                if env.which_arm == "both":
                    numpy_action[:7] = np.clip(numpy_action[:7], -0.1, 0.1)
                    numpy_action[8:15] = np.clip(numpy_action[8:15], -0.1, 0.1)
                    numpy_action[7] = np.clip(numpy_action[7], -0.05, 0.05)
                    numpy_action[15] = np.clip(numpy_action[15], -0.05, 0.05)
                    numpy_action += numpy_observation["observation.state"]

        # 执行动作
        numpy_observation, reward, terminated, truncated, info = env.step(numpy_action)
        rewards.append(reward)

        # Record step data
        js = numpy_observation.get("observation.state", None)
        joint_list = js.tolist() if isinstance(js, np.ndarray) else None
        steps_records.append({
            "object_position": latest_object_position,
            "object_orientation": latest_object_orientation,
            "joint_state": joint_list,
        })

        # 相机帧记录（只记录实际存在于observation中的键，SmolVLA会跳过深度数据）
        for k in cam_keys:
            if k in observation:  # 检查键是否存在（SmolVLA会跳过深度数据）
                frame_map[k].append(observation[k].squeeze(0).cpu().numpy().transpose(1, 2, 0))

        # The rollout is considered done when the success state is reached (i.e. terminated is True),
        # or the maximum number of iterations is reached (i.e. truncated is True)
        done = terminated | truncated | done
        done = done or success_evt.is_set()
        step += 1

        end_time = time.time()
        step_duration = end_time - start_time
        log_model.info(f"Step {step} time: {step_duration:.3f}s")
        
        # 根据ros_rate控制推理速度，确保不会过快
        if step_duration < step_interval:
            sleep_time = step_interval - step_duration
            time.sleep(sleep_time)
            log_model.debug(f"延迟 {sleep_time:.3f}s 以符合推理频率要求")
    
    # Get the speed of environment (i.e. its number of frames per second).
    fps = env.ros_rate
    
    # Only save frames for cameras that were actually recorded (SmolVLA skips depth)
    for cam in cam_keys:
        if cam in frame_map and len(frame_map[cam]) > 0:  # 检查是否有记录的数据
            frames = frame_map[cam]
            output_path = output_directory / f"rollout_{episode}_{cam}.mp4"
            imageio.mimsave(str(output_path), frames, fps=fps)

    # Build and append episode record
    success = success_evt.is_set()

    episode_record.update({
        "success": bool(success),
        "step_count": len(steps_records),
        "steps": steps_records,
    })

    # Load existing file, append, and save
    data = {}
    if json_file_path.exists():
        try:
            with open(json_file_path, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}

    if "episodes" not in data:
        data = {"task": task, "episode_num": 0, "episodes": []}

    data["episodes"].append(episode_record)
    data["episode_num"] = len(data["episodes"])

    with open(json_file_path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    sys.exit(0 if success else 1)  # 返回给父进程

def kuavo_eval(config_path: Path, episode: int):
    main(config_path, episode)
