import lerobot_patches.custom_patches  # Ensure custom patches are applied, DON'T REMOVE THIS LINE!
from lerobot.configs.policies import PolicyFeature
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf, ListConfig
from pathlib import Path
from functools import partial

import torch
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm
import shutil
from hydra.utils import instantiate
from diffusers.optimization import get_scheduler

from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.utils.random_utils import set_seed

from kuavo_train.wrapper.policy.diffusion.DiffusionPolicyWrapper import CustomDiffusionPolicyWrapper
from kuavo_train.wrapper.dataset.LeRobotDatasetWrapper import CustomLeRobotDataset
from kuavo_train.utils.augmenter import crop_image, resize_image, DeterministicAugmenterColor
from kuavo_train.utils.utils import save_rng_state, load_rng_state
from lerobot.policies.act.modeling_act import ACTPolicy
from diffusers.optimization import get_scheduler
from utils.transforms import ImageTransforms, ImageTransformsConfig, ImageTransformConfig

# 12 21修改
from omegaconf import DictConfig, OmegaConf, ListConfig

# Import SmolVLA
try:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    SMOLVLA_AVAILABLE = True
except ImportError:
    SMOLVLA_AVAILABLE = False
    print("Warning: SmolVLA is not available. Please install smolvla dependencies.")

from functools import partial
from contextlib import nullcontext


def parse_split_range(split_str: str) -> list[int] | None:
    """
    解析splits字符串，例如 "0:480" -> [0, 1, 2, ..., 479]
    
    Args:
        split_str: 格式为 "start:end" 的字符串
        
    Returns:
        episode索引列表，如果split_str无效则返回None
    """
    if not split_str or split_str == "0:0":
        return None
    try:
        start, end = map(int, split_str.split(':'))
        if start >= end:
            return None
        return list(range(start, end))
    except (ValueError, AttributeError):
        return None


def get_episodes_from_split(dataset_metadata, split_name: str = "train") -> list[int] | None:
    """
    从数据集元数据中获取指定split的episode列表
    
    Args:
        dataset_metadata: LeRobotDatasetMetadata对象
        split_name: split名称，如 "train" 或 "val"
        
    Returns:
        episode索引列表，如果split不存在则返回None
    """
    splits = dataset_metadata.info.get("splits", {})
    if split_name not in splits:
        return None
    return parse_split_range(splits[split_name])


def build_augmenter(cfg):
    """Since operations such as cropping and resizing in LeRobot are implemented at the model level
    rather than at the data level, we provide only RGB image augmentations on the data side here,
    with support for customization. For more details, refer to configs/policy/diffusion_config.yaml.
    To define custom transformations, please see utils.transforms.py."""

    img_tf_cfg = ImageTransformsConfig(
        enable=cfg.get("enable", False),
        max_num_transforms=cfg.get("max_num_transforms", 3),
        random_order=cfg.get("random_order", False),
        tfs={}
    )

    # deal tfs part
    if "tfs" in cfg:
        for name, tf_dict in cfg["tfs"].items():
            img_tf_cfg.tfs[name] = ImageTransformConfig(
                weight=tf_dict.get("weight", 1.0),
                type=tf_dict.get("type", "Identity"),
                kwargs=tf_dict.get("kwargs", {}),
            )
    return ImageTransforms(img_tf_cfg)


def build_delta_timestamps(dataset_metadata, policy_cfg):
    """Build delta timestamps for observations and actions."""
    obs_indices = getattr(policy_cfg, "observation_delta_indices", None)
    act_indices = getattr(policy_cfg, "action_delta_indices", None)
    if obs_indices is None and act_indices is None:
        return None

    delta_timestamps = {}
    for key in dataset_metadata.info["features"]:
        if "observation" in key and obs_indices is not None:
            delta_timestamps[key] = [i / dataset_metadata.fps for i in obs_indices]
        elif "action" in key and act_indices is not None:
            delta_timestamps[key] = [i / dataset_metadata.fps for i in act_indices]

    return delta_timestamps if delta_timestamps else None


def build_optimizer_and_scheduler(policy, cfg, total_frames):
    """Return optimizer and scheduler."""
    optimizer = policy.config.get_optimizer_preset().build(policy.parameters())
    # If `max_training_step` is specified, it takes precedence;
    # otherwise, the value is automatically determined based on `max_epoch`.
    if cfg.training.max_training_step is None:
        updates_per_epoch = (total_frames // (cfg.training.batch_size * cfg.training.accumulation_steps)) + 1
        num_training_steps = cfg.training.max_epoch * updates_per_epoch
    else:
        num_training_steps = cfg.training.max_training_step
    lr_scheduler = policy.config.get_scheduler_preset()
    if lr_scheduler is not None:
        lr_scheduler = lr_scheduler.build(optimizer, num_training_steps)
    else:
        lr_scheduler = get_scheduler(
            name=cfg.training.scheduler_name,
            optimizer=optimizer,
            num_warmup_steps=cfg.training.scheduler_warmup_steps,
            num_training_steps=num_training_steps,
        )

    # or you can set your optimizer and lr_scheduler here and replace it.
    return optimizer, lr_scheduler


# 12.21修改
def build_policy_config(cfg, input_features, output_features):
    def _normalize_feature_dict(d: Any) -> dict[str, PolicyFeature]:
        if isinstance(d, DictConfig):
            d = OmegaConf.to_container(d, resolve=True)
        if not isinstance(d, dict):
            raise TypeError(f"Expected dict or DictConfig, got {type(d)}")

        return {
            k: PolicyFeature(**v) if isinstance(v, dict) and not isinstance(v, PolicyFeature) else v
            for k, v in d.items()
        }

    def _convert_omegaconf_to_native(obj):
        """递归转换所有 OmegaConf 对象为原生 Python 对象"""
        if isinstance(obj, (DictConfig, ListConfig)):
            return OmegaConf.to_container(obj, resolve=True)
        elif isinstance(obj, dict):
            return {k: _convert_omegaconf_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return type(obj)(_convert_omegaconf_to_native(item) for item in obj)
        else:
            return obj

    policy_cfg = instantiate(
        cfg.policy,
        input_features=input_features,
        output_features=output_features,
        device=cfg.training.device,
    )

    policy_cfg.input_features = _normalize_feature_dict(policy_cfg.input_features)
    policy_cfg.output_features = _normalize_feature_dict(policy_cfg.output_features)

    #  递归转换所有 OmegaConf 对象为原生 Python 对象
    import dataclasses
    for field in dataclasses.fields(policy_cfg):
        value = getattr(policy_cfg, field.name)
        converted_value = _convert_omegaconf_to_native(value)
        setattr(policy_cfg, field.name, converted_value)

    return policy_cfg


def build_policy(name, policy_cfg, dataset_stats):
    policy_dict = {
        "diffusion": CustomDiffusionPolicyWrapper,
        "act": ACTPolicy,
    }

    # Add SmolVLA if available
    if SMOLVLA_AVAILABLE:
        policy_dict["smolvla"] = SmolVLAPolicy

    if name not in policy_dict:
        raise ValueError(f"Policy {name} not supported. Available policies: {list(policy_dict.keys())}")

    policy = policy_dict[name](policy_cfg, dataset_stats)

    return policy


@hydra.main(config_path="../configs/policy/", config_name="diffusion_config", version_base=None)
def main(cfg: DictConfig):
    set_seed(cfg.training.seed)

    # Setup output directory
    output_directory = Path(cfg.training.output_directory) / f"run_{cfg.timestamp}"
    output_directory.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(output_directory))

    device = torch.device(cfg.training.device)

    # Dataset metadata and features
    dataset_metadata = LeRobotDatasetMetadata(cfg.repoid, root=cfg.root)
    print("camera_keys:", dataset_metadata.camera_keys)
    print("Original dataset features:", dataset_metadata.features)

    features = dataset_to_policy_features(dataset_metadata.features)
    input_features = {k: ft for k, ft in features.items() if ft.type is not FeatureType.ACTION}
    output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}

    print(f"Input features: {input_features}")
    print(f"Output features: {output_features}")

    # instantiate the policy
    policy_cfg = build_policy_config(cfg, input_features, output_features)
    print("policy_cfg", policy_cfg)

    # Build policy
    policy = build_policy(cfg.policy_name, policy_cfg, dataset_stats=dataset_metadata.stats)
    optimizer, lr_scheduler = build_optimizer_and_scheduler(policy, cfg, dataset_metadata.info["total_frames"])

    # ===== AMP setup (FIX bf16 + GradScaler issue) =====
    # Note: You were reading use_amp from cfg.policy; keep that behavior.
    amp_requested = bool(getattr(cfg.policy, "use_amp", False))
    amp_enabled = amp_requested and device.type == "cuda"

    # Move policy to device first, so we can inspect param dtype reliably.
    policy.train().to(device)

    # Determine model dtype; SmolVLA often uses bf16 weights.
    sample_param = next(policy.parameters())
    model_dtype = sample_param.dtype
    use_bf16 = (model_dtype == torch.bfloat16)
    use_fp16 = (model_dtype == torch.float16)

    print(f"✅ model param dtype: {model_dtype}")
    if use_bf16:
        print("ℹ️ Using BF16 weights: enable autocast BF16, DISABLE GradScaler (bf16 doesn't need scaling).")
    elif use_fp16:
        print("ℹ️ Using FP16 weights: enable autocast FP16, ENABLE GradScaler.")
    else:
        print("ℹ️ Using FP32 weights: if AMP enabled, autocast FP16 + GradScaler.")

    # autocast dtype:
    # - If model is bf16: use bf16 autocast
    # - Else: use fp16 autocast when AMP is enabled
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16

    def make_autocast(enabled: bool):
        if not enabled:
            return nullcontext()
        if device.type == "cuda":
            # Explicit dtype is important; do NOT rely on default.
            if hasattr(torch, "autocast"):
                return torch.autocast(device_type="cuda", dtype=autocast_dtype)
            else:
                from torch.cuda.amp import autocast as cuda_autocast  # noqa
                return cuda_autocast(dtype=autocast_dtype)
        return nullcontext()

    # GradScaler should be used for FP16, not BF16.
    scaler_enabled = amp_enabled and (not use_bf16)
    if hasattr(torch, "amp"):
        scaler = torch.amp.GradScaler(device=device.type, enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    print(f"Using AMP autocast: {amp_enabled} | autocast_dtype: {autocast_dtype} | GradScaler: {scaler_enabled}")
    print(f"Total parameters: {sum(p.numel() for p in policy.parameters()):,}")

    # Initialize training state variables
    start_epoch = 0
    steps = 0
    best_loss = float('inf')

    # ===== Resume logic (perfect resume for AMP & RNG) =====
    if cfg.training.resume and cfg.training.resume_timestamp:
        resume_path = Path(cfg.training.output_directory) / cfg.training.resume_timestamp
        print("Resuming from:", resume_path)
        try:
            # Load RNG state
            load_rng_state(resume_path / "rng_state.pth")

            # Load policy
            policy = policy.from_pretrained(resume_path, strict=True)

            # Re-init optimizer/scheduler for new policy instance
            optimizer, lr_scheduler = build_optimizer_and_scheduler(policy, cfg, dataset_metadata.info["total_frames"])

            # Load optimizer, scheduler, scaler and training state
            checkpoint = torch.load(resume_path / "learning_state.pth", map_location=device)
            optimizer.load_state_dict(checkpoint["optimizer"])

            if "lr_scheduler" in checkpoint:
                lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

            # Move policy to device again after loading
            policy.train().to(device)

            # Recompute dtype/scaler flags after loading (in case dtype changes)
            sample_param = next(policy.parameters())
            model_dtype = sample_param.dtype
            use_bf16 = (model_dtype == torch.bfloat16)
            autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16
            scaler_enabled = amp_enabled and (not use_bf16)
            if hasattr(torch, "amp"):
                scaler = torch.amp.GradScaler(device=device.type, enabled=scaler_enabled)
            else:
                scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

            if "scaler" in checkpoint and scaler_enabled and checkpoint["scaler"] is not None:
                scaler.load_state_dict(checkpoint["scaler"])

            if "steps" in checkpoint:
                steps = checkpoint["steps"]

            if "epoch" in checkpoint:
                start_epoch = checkpoint["epoch"]

            if "best_loss" in checkpoint:
                best_loss = checkpoint["best_loss"]

            # Copy and load log_event
            for file in resume_path.glob("events.*"):
                shutil.copy(file, output_directory)

            print(f"Resumed training from epoch {start_epoch}, step {steps}")
            print(f"✅ model param dtype after resume: {model_dtype}")
            print(f"Using AMP autocast: {amp_enabled} | autocast_dtype: {autocast_dtype} | GradScaler: {scaler_enabled}")
        except Exception as e:
            print("Failed to load checkpoint:", e)
            return
    else:
        print("Training from scratch!")

    # Build dataset and dataloader
    delta_timestamps = build_delta_timestamps(dataset_metadata, policy_cfg)

    image_transforms = build_augmenter(cfg.training.RGB_Augmenter)

    # 检查是否需要覆盖任务描述（主要用于SmolVLA）
    override_task_desc = OmegaConf.select(cfg, "training.override_task_description", default=None)

    # 获取训练集和验证集的episode列表
    splits_info = dataset_metadata.info.get("splits", {})
<<<<<<< HEAD
    print(f"📊 数据集splits信息: {splits_info}")
=======
    print(f" 数据集splits信息: {splits_info}")
>>>>>>> 6b8fff230a577e8e96884a8bf6a7047319ee4a25
    
    train_episodes = get_episodes_from_split(dataset_metadata, "train")
    val_episodes = get_episodes_from_split(dataset_metadata, "val")

    # 如果没有找到train split，使用所有episodes作为训练集
    if train_episodes is None:
        print("⚠️  未找到训练集split，使用所有episodes作为训练集")
        train_episodes = None  # None表示使用所有episodes
    else:
        print(f"✅ 找到训练集split: {len(train_episodes)} episodes (episode {train_episodes[0]} 到 {train_episodes[-1]})")

    # 创建训练集
    train_dataset = CustomLeRobotDataset(
        cfg.repoid,
        delta_timestamps=delta_timestamps,
        root=cfg.root,
        episodes=train_episodes,  # 指定训练集episodes
        image_transforms=image_transforms,
        override_task_description=override_task_desc,  # 传递任务描述覆盖
    )

    # 创建验证集（如果存在）
    val_dataset = None
    val_dataloader = None
    if val_episodes:
        print(f"✅ 找到验证集split: {len(val_episodes)} episodes")
        val_dataset = CustomLeRobotDataset(
            cfg.repoid,
            delta_timestamps=delta_timestamps,
            root=cfg.root,
            episodes=val_episodes,  # 指定验证集episodes
            image_transforms=None,  # 验证集不使用数据增强
            override_task_description=override_task_desc,
        )
        val_dataloader = DataLoader(
            val_dataset,
            num_workers=cfg.training.num_workers,
            batch_size=cfg.training.batch_size,
            shuffle=False,  # 验证集不打乱
            pin_memory=(device.type != "cpu"),
            drop_last=False,
            prefetch_factor=1,
        )
    else:
        print("ℹ️  未找到验证集split，将只进行训练（无验证步骤）")

    # 获取验证频率（每N个epoch验证一次）
    val_freq_epoch = OmegaConf.select(cfg, "training.val_freq_epoch", default=1)
    use_val_for_best = OmegaConf.select(cfg, "training.use_val_for_best", default=True)

    # Training loop
    for epoch in range(start_epoch, cfg.training.max_epoch):
        train_dataloader = DataLoader(
            train_dataset,  # 使用训练集
            num_workers=cfg.training.num_workers,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            pin_memory=(device.type != "cpu"),
            drop_last=cfg.training.drop_last,
            prefetch_factor=1,
        )

        epoch_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{cfg.training.max_epoch}")

        total_loss = 0.0
        num_batches = 0
        for batch in epoch_bar:
            batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            with make_autocast(amp_enabled):
                loss, _ = policy.forward(batch)

            scaled_loss = loss / cfg.training.accumulation_steps

            # Backward
            if scaler_enabled:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            # Step on accumulation boundary (FIX off-by-one)
            if (steps + 1) % cfg.training.accumulation_steps == 0:
                if scaler_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()

            if steps % cfg.training.log_freq == 0:
                writer.add_scalar("train/loss", scaled_loss.item(), steps)
                writer.add_scalar("train/lr", lr_scheduler.get_last_lr()[0], steps)
                epoch_bar.set_postfix(loss=f"{scaled_loss.item():.3f}", step=steps, lr=lr_scheduler.get_last_lr()[0])

            steps += 1
            total_loss += scaled_loss.item()
            num_batches += 1

        # 计算平均训练loss
        avg_train_loss = total_loss / num_batches if num_batches > 0 else 0.0
        writer.add_scalar("train/epoch_loss", avg_train_loss, epoch)

        # 验证步骤
        if val_dataset is not None and (epoch + 1) % val_freq_epoch == 0:
            policy.eval()
            val_loss = 0.0
            val_steps = 0
            with torch.no_grad():
                val_bar = tqdm(val_dataloader, desc="Validation")
                for val_batch in val_bar:
                    val_batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) 
                                for k, v in val_batch.items()}
                    
                    with make_autocast(amp_enabled):
                        loss, _ = policy.forward(val_batch)
                    
                    val_loss += loss.item()
                    val_steps += 1
                    val_bar.set_postfix(val_loss=f"{loss.item():.4f}")
            
            avg_val_loss = val_loss / val_steps if val_steps > 0 else 0.0
            writer.add_scalar("val/loss", avg_val_loss, epoch)
            print(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
            
            # 根据验证集loss保存最佳模型
            if use_val_for_best:
                if avg_val_loss < best_loss:
                    best_loss = avg_val_loss
                    policy.save_pretrained(output_directory / "best")
                    print(f"✅ 保存最佳模型 (Val Loss: {avg_val_loss:.4f})")
            else:
                # 使用训练集loss保存最佳模型（向后兼容）
                if avg_train_loss < best_loss:
                    best_loss = avg_train_loss
                    policy.save_pretrained(output_directory / "best")
                    print(f"✅ 保存最佳模型 (Train Loss: {avg_train_loss:.4f})")
            
            policy.train()  # 切换回训练模式
        else:
            # 没有验证集时，使用训练集loss保存最佳模型
            if not use_val_for_best or val_dataset is None:
                if avg_train_loss < best_loss:
                    best_loss = avg_train_loss
                    policy.save_pretrained(output_directory / "best")
                    print(f"✅ 保存最佳模型 (Train Loss: {avg_train_loss:.4f})")

        # Save checkpoint every N epochs
        if (epoch + 1) % cfg.training.save_freq_epoch == 0:
            policy.save_pretrained(output_directory / f"epoch{epoch+1}")

        # Save last checkpoint (includes AMP scaler & progress for perfect resume)
        policy.save_pretrained(output_directory)

        checkpoint = {
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler_enabled else None,
            "steps": steps,
            "epoch": epoch + 1,
            "best_loss": best_loss
        }
        torch.save(checkpoint, output_directory / "learning_state.pth")
        save_rng_state(output_directory / "rng_state.pth")

    writer.close()


if __name__ == "__main__":
    main()
