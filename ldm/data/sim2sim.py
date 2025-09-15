import os
import numpy as np
import PIL
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import pickle
import imageio

from turbojpeg import TurboJPEG
from turbojpeg import TJPF_RGB

from collections import defaultdict
import numpy as np
import threading
import time

timing_stats = defaultdict(list)
timing_lock = threading.Lock()  # 添加锁以确保线程安全
batch_counter = 0
print_interval = 10  # 每10个批次打印一次统计结果

def timing_decorator(func_name):
    """函数计时装饰器"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            elapsed = time.time() - start_time
            with timing_lock:
                timing_stats[func_name].append(elapsed)
            return result
        return wrapper
    return decorator


class TimingContext:
    """上下文管理器用于代码块计时"""
    def __init__(self, name):
        self.name = name
        self.start_time = None
        
    def __enter__(self):
        self.start_time = time.time()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        with timing_lock:
            timing_stats[self.name].append(elapsed)


def print_timing_stats():
    """打印时间统计信息"""
    print("\n===== 数据加载时间统计 =====")
    for operation, times in sorted(timing_stats.items()):
        if times:
            avg_time = sum(times) / len(times)
            max_time = max(times)
            min_time = min(times)
            print(f"{operation:<30} - 平均: {avg_time*1000:.2f}ms, 最大: {max_time*1000:.2f}ms, 最小: {min_time*1000:.2f}ms, 调用次数: {len(times)}")
    print("=========================\n")


class Sim2SimEmpty(Dataset):
    def __init__(self):
        pass

    def __len__(self):
        return int(1e6)

    def __getitem__(self, i):
        example = {
            "canonical_image": np.random.rand(256, 256, 3),
            "random_image": np.random.rand(256, 256, 3),
        }
        return example


class Sim2SimBase(Dataset):
    def __init__(self,
                 len_file=None,
                 data_root=None,
                 split="train",
                 original_size=(240, 320),
                 out_size=(256, 256),
                 crop_ratio=0.95,
                 flip_p=0.5,
                 interpolation="bicubic"
                 ):
        with TimingContext("dataset_initialization"):
            # Initialize missing seed tracking first
            self._missing_seeds_logged = set()  # Track logged missing seeds to avoid spam
            self._missing_seeds_count = 0  # Count total missing seeds encountered

            self.jpeg = TurboJPEG()

            if data_root is None:
                raise ValueError("data_root must be provided for Sim2SimBase")

            self.data_root = data_root

            # Auto-generate cnt file if not provided or missing
            self.len_file_path = None
            if len_file is None:
                self.len_file_path = os.path.join(self.data_root, "cnt.pkl")
            else:
                self.len_file_path = len_file

            if not os.path.exists(self.len_file_path):
                # Generate and persist a list of max step values per seed
                out_dir = os.path.dirname(self.len_file_path) or self.data_root
                os.makedirs(out_dir, exist_ok=True)
                self._generate_cnt(self.len_file_path)

            with open(self.len_file_path, "rb") as f:
                self.len_file = pickle.load(f)

            # Convert from max-step (e.g. 180) to usable step count (e.g. 19)
            self.len_file = [(length - 1) // 10 + 1 if length and length > 0 else 0 for length in self.len_file]

            train_len = int(len(self.len_file) * 0.99)

            if split == "train":
                self.len_file = self.len_file[:train_len]
                self.start_len = 0
            else:
                self.len_file = self.len_file[train_len:]
                self.start_len = train_len

            self.cum_len = np.cumsum(self.len_file)

            # Ensure parameters are in correct format (handle OmegaConf ListConfig)
            if hasattr(original_size, '__iter__') and not isinstance(original_size, str):
                self.original_size = tuple(original_size)
            else:
                self.original_size = original_size

            if hasattr(out_size, '__iter__') and not isinstance(out_size, str):
                self.out_size = tuple(out_size)
            else:
                self.out_size = out_size

            self.crop_ratio = crop_ratio
            self.split = split

            self.interpolation = {
                "bilinear": PIL.Image.BILINEAR,
                "bicubic": PIL.Image.BICUBIC,
                "lanczos": PIL.Image.LANCZOS,
            }[interpolation]

            # Build transforms list - skip cropping if crop_ratio=1.0 (full image)
            self.transforms = []

            if self.crop_ratio < 1.0:
                # Only add cropping if we're actually cropping
                crop_size = [int(self.original_size[0] * self.crop_ratio), int(self.original_size[1] * self.crop_ratio)]
                if self.split == "train":
                    self.transforms.append(transforms.RandomCrop(size=crop_size))
                    print(f"Using RandomCrop (train): {crop_size} ({self.crop_ratio*100:.1f}% of image)")
                else:
                    self.transforms.append(transforms.CenterCrop(size=crop_size))
                    print(f"Using CenterCrop (val/test): {crop_size} ({self.crop_ratio*100:.1f}% of image)")
            else:
                print(f"NO CROPPING: Using full image {self.original_size}")

            # Always add resize transform
            self.transforms.append(transforms.Resize(self.out_size, interpolation=self.interpolation))

            # Augmentations intended ONLY for the random/source image
            # Apply geometric and photometric jitter to rand, keep canonical stable
            self.rand_only_transforms = [
                transforms.RandomRotation(degrees=[-5.0, 5.0], expand=False),
                transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)  # , hue=0.08)
            ]

            with TimingContext("get item example"):
                example = self.__getitem__(0)

    def _generate_cnt(self, out_path: str):
        """Scan `data_root` and create a cnt.pkl listing max available step value per seed.

        For each `seed_*` directory, look into `ep_0` and find matching pairs of
        files for both random and canonical images whose step number is a multiple
        of 10. Record the maximum such step value (e.g., 180). If none are found,
        record 0.
        """
        seed_dirs = []
        try:
            seed_dirs = sorted(
                d for d in (os.listdir(self.data_root) if os.path.isdir(self.data_root) else [])
                if d.startswith("seed_") and os.path.isdir(os.path.join(self.data_root, d))
            )
        except FileNotFoundError:
            seed_dirs = []

        max_steps = []
        for sd in seed_dirs:
            ep_dir = os.path.join(self.data_root, sd, "ep_0")
            if not os.path.isdir(ep_dir):
                max_steps.append(0)
                continue

            try:
                files = os.listdir(ep_dir)
            except Exception:
                files = []

            cano_steps = set()
            rand_steps = set()
            for fn in files:
                if fn.endswith('.jpg') and 'step_' in fn:
                    try:
                        step_str = fn.split('step_')[-1].split('.')[0]
                        step_val = int(step_str)
                    except Exception:
                        continue
                    if fn.startswith('env_cano_cam_third_step_'):
                        cano_steps.add(step_val)
                    elif fn.startswith('env_rand_cam_third_step_'):
                        rand_steps.add(step_val)

            valid = sorted(x for x in (cano_steps & rand_steps) if x % 10 == 0)
            max_steps.append(valid[-1] if valid else 0)

        # If no seeds found, still create an empty list to avoid crashes
        with open(out_path, 'wb') as f:
            pickle.dump(max_steps, f)

    def __len__(self):
        return self.cum_len[-1]

    def __getitem__(self, index):
        # Retry mechanism for missing seeds
        max_retries = 50  # Increased since we're skipping entire seeds
        original_index = index

        for retry in range(max_retries):
            file_index = np.argmax(self.cum_len > index)
            if file_index:
                step = index - self.cum_len[file_index - 1]
            else:
                step = index

            seed_name = f"seed_{file_index + self.start_len}"
            seed_dir = os.path.join(self.data_root, seed_name)

            # Check if the entire seed directory exists
            if not os.path.exists(seed_dir):
                # Only log missing seeds once and provide summary
                if seed_name not in self._missing_seeds_logged:
                    self._missing_seeds_logged.add(seed_name)
                    self._missing_seeds_count += 1
                    # Only print summary every 50 missing seeds to reduce log clutter
                    if self._missing_seeds_count % 50 == 1:
                        print(f"Info: Skipping missing seeds (total so far: {self._missing_seeds_count}). Training continues with valid data.")

                # Skip to next seed by moving to the next file_index
                if file_index < len(self.cum_len) - 1:
                    index = self.cum_len[file_index]  # Start of next seed
                else:
                    index = (index + 1) % len(self)  # Wrap around
                continue

            with TimingContext("load_image"):
                image_0_path = os.path.join(seed_dir, "ep_0", f"env_rand_cam_third_step_{step * 10}.jpg")
                image_1_path = os.path.join(seed_dir, "ep_0", f"env_cano_cam_third_step_{step * 10}.jpg")

                # Check if both files exist
                if os.path.exists(image_0_path) and os.path.exists(image_1_path):
                    try:
                        with open(image_0_path, 'rb') as f0, open(image_1_path, 'rb') as f1:
                            jpeg_1 = f1.read()
                            jpeg_0 = f0.read()
                            image_0 = self.jpeg.decode(jpeg_0, pixel_format=TJPF_RGB)
                            image_1 = self.jpeg.decode(jpeg_1, pixel_format=TJPF_RGB)
                            break  # Successfully loaded, exit retry loop
                    except Exception as e:
                        print(f"Warning: Failed to decode images at {seed_name}, step {step}: {e}")
                        # Try next step in same seed
                        index = (index + 1) % len(self)
                        continue
                else:
                    # Files missing in this seed, skip to next seed (suppress individual warnings)
                    if seed_name not in self._missing_seeds_logged:
                        self._missing_seeds_logged.add(seed_name)
                        self._missing_seeds_count += 1

                    if file_index < len(self.cum_len) - 1:
                        index = self.cum_len[file_index]  # Start of next seed
                    else:
                        index = (index + 1) % len(self)  # Wrap around
                    continue

                if index == original_index:
                    # We've cycled through all indices, create dummy data
                    print(f"Error: Could not find any valid images after checking all seeds. Using dummy data.")
                    image_0 = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
                    image_1 = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
                    break
        else:
            # Max retries exceeded, use dummy data
            print(f"Error: Max retries ({max_retries}) exceeded for index {original_index}. Using dummy data.")
            image_0 = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
            image_1 = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)

        with TimingContext("image process"):
            image_0 = np.array(image_0)
            image_1 = np.array(image_1)

            images = np.stack((image_0, image_1), axis=0)
            images = torch.from_numpy(images)  # (2, h, w, c)
            images = torch.einsum('k h w c -> k c h w', images)

            for transform in self.transforms:
                images = transform(images)
            
            image_0, image_1 = images[0], images[1]

            for transform in self.rand_only_transforms:
                image_0 = transform(image_0)

            image_0 = torch.einsum('c h w -> h w c', image_0)
            image_1 = torch.einsum('c h w -> h w c', image_1)

            image_0 = (image_0 / 127.5 - 1.0).float().numpy()
            image_1 = (image_1 / 127.5 - 1.0).float().numpy()

            example = dict(
                canonical_image=image_1,
                random_image=image_0
            )

        return example

class Sim2SimBasePre(Dataset):
    def __init__(self,
                 len_file,
                 data_root,
                 split,
                 ):
        with TimingContext("dataset_initialization"):
            self.jpeg = TurboJPEG()

            self.data_root = data_root

            with open(len_file, "rb") as f:
                self.len_file = pickle.load(f)

            self.len_file = [(length - 1) // 10 + 1 if length > 0 else 0 for length in self.len_file]

            train_len = int(len(self.len_file) * 0.99)

            if split == "train":
                self.len_file = self.len_file[:train_len]
                self.start_len = 0
            else:
                self.len_file = self.len_file[train_len:]
                self.start_len = train_len

            self.cum_len = np.cumsum(self.len_file)


            with TimingContext("get item example"):
                example = self.__getitem__(0)

    def __len__(self):
        return self.cum_len[-1]

    def __getitem__(self, index):
        file_index = np.argmax(self.cum_len > index)
        if file_index:
            step = index - self.cum_len[file_index - 1]
        else:
            step = index

        with TimingContext("load_image"):
            image_0_path = os.path.join(self.data_root, f"seed_{file_index + self.start_len}", f"processed_env_rand_cam_third_step_{step * 10}.jpg")
            image_1_path = os.path.join(self.data_root, f"seed_{file_index + self.start_len}", f"processed_env_cano_cam_third_step_{step * 10}.jpg")

            with open(image_0_path, 'rb') as f0, open(image_1_path, 'rb') as f1:
                jpeg_1 = f1.read()
                jpeg_0 = f0.read()
                image_0 = self.jpeg.decode(jpeg_0, pixel_format=TJPF_RGB)  #0
                image_1 = self.jpeg.decode(jpeg_1, pixel_format=TJPF_RGB)  #0

        with TimingContext("image process"):
            image_0 = image_0.astype(np.float32)
            image_1 = image_1.astype(np.float32)

            image_0 = (image_0 - 127.5) / 127.5
            image_1 = (image_1 - 127.5) / 127.5

        example = dict(
            canonical_image=image_1,
            random_image=image_0
        )

        return example


class Sim2SimDrawer(Dataset):
    def __init__(self,
                 info_file,
                 data_root,
                 split,
                 original_size=(240, 320),
                 out_size=(256, 256),
                 crop_ratio=0.95,
                 flip_p=0.5,
                 interpolation="bicubic"
                 ):
        self.data_root = data_root

        with open(info_file, "rb") as f:
            self.info_file = pickle.load(f)

        self.len_file = [(length - 1) // 10 + 1 if length > 0 else 0 for seed, suc, length in self.info_file]

        train_len = int(len(self.len_file) * 0.99)

        if split == "train":
            self.len_file = self.len_file[:train_len]
            self.start_len = 0
        else:
            self.len_file = self.len_file[train_len:]
            self.start_len = train_len

        self.cum_len = np.cumsum(self.len_file)

        self.out_size = out_size
        self.interpolation = {
            "bilinear": PIL.Image.BILINEAR,
            "bicubic": PIL.Image.BICUBIC,
            "lanczos": PIL.Image.LANCZOS,
        }[interpolation]

        self.transforms = [
            transforms.RandomCrop(size=[int(original_size[0] * crop_ratio), int(original_size[1] * crop_ratio)]),
            transforms.Resize(out_size, interpolation=self.interpolation),
            # transforms.RandomRotation(degrees=[-15.0, 15.0], expand=False),
            # transforms.RandomHorizontalFlip(p=flip_p),
        ]
        self.rand_only_transforms = [
            transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)  # , hue=0.08)
        ]

    def __len__(self):
        return self.cum_len[-1]

    def __getitem__(self, index):
        file_index = np.argmax(self.cum_len > index)
        if file_index:
            step = index - self.cum_len[file_index - 1]
        else:
            step = index

        image_0 = Image.open(os.path.join(self.data_root, f"seed_{file_index + self.start_len}", f"step_{step * 10}_cam_third_rand.jpg"))
        image_1 = Image.open(os.path.join(self.data_root, f"seed_{file_index + self.start_len}", f"step_{step * 10}_cam_third_cano.jpg"))

        image_0 = np.array(image_0)
        image_1 = np.array(image_1)

        images = np.stack((image_0, image_1), axis=0)
        images = torch.from_numpy(images)  # (2, h, w, c)
        images = torch.einsum('k h w c -> k c h w', images)

        for transform in self.transforms:
            images = transform(images)

        image_0, image_1 = images[0], images[1]

        for transform in self.rand_only_transforms:
            image_0 = transform(image_0)

        image_0 = torch.einsum('c h w -> h w c', image_0)
        image_1 = torch.einsum('c h w -> h w c', image_1)

        image_0 = (image_0 / 127.5 - 1.0).float().numpy()
        image_1 = (image_1 / 127.5 - 1.0).float().numpy()

        example = dict(
            canonical_image=image_1,
            random_image=image_0
        )

        return example


class Sim2Sim_2Cam(Dataset):
    def __init__(self,
                 len_file,
                 data_root,
                 split,
                 original_size=(240, 320),
                 out_size=(256, 256),
                 crop_ratio=0.95,
                 flip_p=0.5,
                 interpolation="bicubic"
                 ):
        self.data_root = data_root

        with open(len_file, "rb") as f:
            self.len_file = pickle.load(f)

        self.len_file = [(length - 1) // 10 + 1 if length > 0 else 0 for length in self.len_file]

        train_len = int(len(self.len_file) * 0.99)

        if split == "train":
            self.len_file = self.len_file[:train_len]
            self.start_len = 0
        else:
            self.len_file = self.len_file[train_len:]
            self.start_len = train_len

        self.cum_len = np.cumsum(self.len_file)

        self.out_size = out_size
        self.interpolation = {
            "bilinear": PIL.Image.BILINEAR,
            "bicubic": PIL.Image.BICUBIC,
            "lanczos": PIL.Image.LANCZOS,
        }[interpolation]

        self.transforms = [
            transforms.RandomCrop(size=[int(original_size[0] * crop_ratio), int(original_size[1] * crop_ratio)]),
            transforms.Resize(out_size, interpolation=self.interpolation),
            # transforms.RandomRotation(degrees=[-15.0, 15.0], expand=False),
            # transforms.RandomHorizontalFlip(p=flip_p),
        ]
        self.rand_only_transforms = [
            transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)  # , hue=0.08)
        ]

        self.random_state = np.random.RandomState(23)

    def __len__(self):
        return self.cum_len[-1]

    def __getitem__(self, index):
        file_index = np.argmax(self.cum_len > index)
        if file_index:
            step = index - self.cum_len[file_index - 1]
        else:
            step = index

        if self.random_state.rand() < 0.5:
            cam = "third"
        else:
            cam = "wrist"

        image_0 = Image.open(os.path.join(self.data_root, f"seed_{file_index + self.start_len}", f"env_rand_cam_{cam}_step_{step * 10}.jpg"))
        image_1 = Image.open(os.path.join(self.data_root, f"seed_{file_index + self.start_len}", f"env_cano_cam_{cam}_step_{step * 10}.jpg"))

        image_0 = np.array(image_0)
        image_1 = np.array(image_1)

        images = np.stack((image_0, image_1), axis=0)
        images = torch.from_numpy(images)  # (2, h, w, c)
        images = torch.einsum('k h w c -> k c h w', images)

        for transform in self.transforms:
            images = transform(images)

        image_0, image_1 = images[0], images[1]

        for transform in self.rand_only_transforms:
            image_0 = transform(image_0)

        image_0 = torch.einsum('c h w -> h w c', image_0)
        image_1 = torch.einsum('c h w -> h w c', image_1)

        image_0 = (image_0 / 127.5 - 1.0).float().numpy()
        image_1 = (image_1 / 127.5 - 1.0).float().numpy()

        example = dict(
            canonical_image=image_1,
            random_image=image_0
        )

        return example



class Sim2SimReal(Dataset):
    def __init__(self,
                 data_paths,
                 original_size=(480, 640),
                 out_size=(256, 256),
                 crop_ratio=60/70,
                 interpolation="bicubic"
                 ):
        self.data_paths = data_paths

        # Ensure parameters are in correct format (handle OmegaConf ListConfig)
        if hasattr(original_size, '__iter__') and not isinstance(original_size, str):
            self.original_size = tuple(original_size)
        else:
            self.original_size = original_size

        if hasattr(out_size, '__iter__') and not isinstance(out_size, str):
            self.out_size = tuple(out_size)
        else:
            self.out_size = out_size

        self.crop_ratio = crop_ratio

        self.interpolation = {
            "bilinear": PIL.Image.BILINEAR,
            "bicubic": PIL.Image.BICUBIC,
            "lanczos": PIL.Image.LANCZOS,
        }[interpolation]

        # Build transforms list - skip cropping if crop_ratio=1.0 (full image)
        self.transforms = []

        if self.crop_ratio < 1.0:
            # Only add cropping if we're actually cropping
            crop_size = [int(self.original_size[0] * self.crop_ratio), int(self.original_size[1] * self.crop_ratio)]
            self.transforms.append(transforms.CenterCrop(size=crop_size))
            print(f"Sim2SimReal using CenterCrop: {crop_size} ({self.crop_ratio*100:.1f}% of image)")
        else:
            print(f"Sim2SimReal NO CROPPING: Using full image {self.original_size}")

        # Always add resize transform
        self.transforms.append(transforms.Resize(self.out_size, interpolation=self.interpolation))

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, index):
        path = self.data_paths[index]

        image = Image.open(path)
        image = np.array(image)

        image = torch.from_numpy(image)  # (h, w, c)
        image = torch.einsum('h w c -> c h w', image)

        for transform in self.transforms:
            image = transform(image)

        image = torch.einsum('c h w -> h w c', image)

        image = (image / 127.5 - 1.0).float().numpy()
        unknown = np.zeros_like(image)

        example = dict(
            canonical_image=unknown,
            random_image=image
        )

        return example



# class LSUNChurchesTrain(LSUNBase):
#     def __init__(self, **kwargs):
#         super().__init__(txt_file="data/lsun/church_outdoor_train.txt", data_root="data/lsun/churches", **kwargs)
#
#
# class LSUNChurchesValidation(LSUNBase):
#     def __init__(self, flip_p=0., **kwargs):
#         super().__init__(txt_file="data/lsun/church_outdoor_val.txt", data_root="data/lsun/churches",
#                          flip_p=flip_p, **kwargs)
#
#
# class LSUNBedroomsTrain(LSUNBase):
#     def __init__(self, **kwargs):
#         super().__init__(txt_file="data/lsun/bedrooms_train.txt", data_root="data/lsun/bedrooms", **kwargs)
#
#
# class LSUNBedroomsValidation(LSUNBase):
#     def __init__(self, flip_p=0.0, **kwargs):
#         super().__init__(txt_file="data/lsun/bedrooms_val.txt", data_root="data/lsun/bedrooms",
#                          flip_p=flip_p, **kwargs)
#
#
# class LSUNCatsTrain(LSUNBase):
#     def __init__(self, **kwargs):
#         super().__init__(txt_file="data/lsun/cat_train.txt", data_root="data/lsun/cats", **kwargs)
#
#
# class LSUNCatsValidation(LSUNBase):
#     def __init__(self, flip_p=0., **kwargs):
#         super().__init__(txt_file="data/lsun/cat_val.txt", data_root="data/lsun/cats",
#                          flip_p=flip_p, **kwargs)


if __name__ == '__main__':
    data_root = "/home/zhouzhiting/Data/panda_data/sim2sim_pd_2"
    len_file = "/home/zhouzhiting/Data/panda_data/sim2sim_pd_2/cnt.pkl"
    
    data_root2 = "/home/zhouzhiting/Data/panda_data/sim2sim_pd_2_processed"
    len_file2 = "/home/zhouzhiting/Data/panda_data/sim2sim_pd_2/cnt.pkl"

    split = "train"
    # dataset = Sim2SimBase(len_file, data_root, split)
    dataset = Sim2SimBasePre(len_file2 ,data_root2, split)


    print_timing_stats()
