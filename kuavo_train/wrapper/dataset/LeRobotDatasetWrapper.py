from lerobot.datasets.lerobot_dataset import LeRobotDataset
from collections.abc import Callable
from pathlib import Path

from pandas import notna
import torchvision
import torchvision.transforms.functional

class CustomLeRobotDataset(LeRobotDataset):
    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        force_cache_sync: bool = False,
        download_videos: bool = True,
        video_backend: str | None = None,
        batch_encoding_size: int = 1,
        override_task_description: str | None = None,  # 新增：覆盖数据集元数据中的任务描述
    ):
        super().__init__(repo_id,
                         root,
                         episodes,
                         image_transforms,
                         delta_timestamps,
                         tolerance_s,
                         revision,
                         force_cache_sync,
                         download_videos,
                         video_backend,
                         batch_encoding_size,
                         )
        
        # 打印加载的episodes信息（用于确认切分是否正确）
        if episodes is not None:
<<<<<<< HEAD
            print(f"📦 数据集加载: {len(episodes)} episodes (episode {episodes[0]} 到 {episodes[-1]})")
        else:
            print(f"📦 数据集加载: 所有episodes (共 {self.meta.total_episodes} 个)")
=======
            print(f" 数据集加载: {len(episodes)} episodes (episode {episodes[0]} 到 {episodes[-1]})")
        else:
            print(f" 数据集加载: 所有episodes (共 {self.meta.total_episodes} 个)")
>>>>>>> 6b8fff230a577e8e96884a8bf6a7047319ee4a25
        
        # 创建全局episode索引到相对索引的映射（用于部分episodes加载）
        # 当使用部分episodes时，episode_data_index是基于相对索引构建的（0, 1, 2, ...）
        # 但hf_dataset中的episode_index仍然是全局索引，需要映射
        if episodes is not None:
            self.episode_to_relative_idx = {ep_idx: rel_idx for rel_idx, ep_idx in enumerate(episodes)}
        else:
            self.episode_to_relative_idx = None
        
        # 保存任务描述覆盖选项
        self.override_task_description = override_task_description
        
        # 如果提供了覆盖描述，显示信息
        if self.override_task_description:
            original_tasks = self.meta.tasks
            print(f" 任务描述覆盖:")
            print(f"   原始描述 (数据集): {original_tasks}")
            print(f"   覆盖描述 (训练用): ['{self.override_task_description}']")
            print(f"   ⚠️  注意：数据集元数据不会被修改，仅影响当前训练")
    

    def __getitem__(self, idx) -> dict:
        item = self.hf_dataset[idx]
        ep_idx_global = item["episode_index"].item()
        
        # 如果使用了部分episodes，需要将全局episode索引映射到相对索引
        # episode_data_index是基于相对索引构建的（0, 1, 2, ...），而不是全局索引
        if self.episode_to_relative_idx is not None:
            ep_idx = self.episode_to_relative_idx[ep_idx_global]
        else:
            ep_idx = ep_idx_global
        # print("before", item.keys())

        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx)
            query_result = self._query_hf_dataset(query_indices)
            # print("padding",item.keys(),padding.keys(),query_indices.keys())
            
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val
            

        if len(self.meta.video_keys) > 0:
            current_ts = item["timestamp"].item()
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            # _query_videos需要全局episode索引，因为视频文件路径基于全局索引
            video_frames = self._query_videos(query_timestamps, ep_idx_global)
            # print("video",video_frames.keys(),item.keys())
            item = {**video_frames, **item}
        # print("after", item.keys())
        # raise ValueError()
        # img = item["observation.images.wrist_cam_l"]
        # depth = item["observation.depth_l"]
        # print(img.shape,img.dtype,img.max())
        # print(depth.shape,depth.dtype,depth.max())
        # import cv2
        # import numpy as np
        # cv2.imwrite("outputs/images/img.png",cv2.cvtColor((img[0].permute(1,2,0).numpy()*255).astype(np.uint8),cv2.COLOR_RGB2BGR))
        # np.save("outputs/images/depth.npy",depth.numpy()[0,0,...].astype(np.uint16))
        # raise ValueError()

        # 12.20修改
        if self.image_transforms is not None:
            image_keys = self.meta.camera_keys
            # 只对 RGB 图像做数据增强，depth 保持不变
            for rgb_cam in image_keys:
                item[rgb_cam] = self.image_transforms(item[rgb_cam])



        # Add task as a string
        task_idx = item["task_index"].item()
        
        # 如果提供了任务描述覆盖，使用覆盖的描述；否则使用元数据中的描述
        if self.override_task_description:
            item["task"] = self.override_task_description
        else:
            item["task"] = self.meta.tasks[task_idx]

        return item
