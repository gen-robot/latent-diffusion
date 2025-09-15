import argparse, os, sys, datetime, glob, importlib, csv
import numpy as np
import time
import torch
import torchvision
import pytorch_lightning as pl

from packaging import version
from omegaconf import OmegaConf
from torch.utils.data import random_split, DataLoader, Dataset, Subset
from functools import partial
from PIL import Image
import imageio

from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning.utilities.distributed import rank_zero_only
from pytorch_lightning.utilities import rank_zero_info

from ldm.data.base import Txt2ImgIterableBaseDataset
from ldm.util import instantiate_from_config
from ldm.data.sim2sim import Sim2SimReal


def get_parser(**parser_kwargs):
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="postfix for logdir",
    )
    parser.add_argument(
        "-r",
        "--resume",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="resume from logdir or checkpoint in logdir",
    )
    parser.add_argument(
        "-b",
        "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
             "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list(),
    )
    parser.add_argument(
        "-t",
        "--train",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="train",
    )
    parser.add_argument(
        "--no-test",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="disable test",
    )
    parser.add_argument(
        "-p",
        "--project",
        help="name of new or path to existing project"
    )
    parser.add_argument(
        "-d",
        "--debug",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="enable post-mortem debugging",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=146,
        help="seed for seed_everything",
    )
    parser.add_argument(
        "-f",
        "--postfix",
        type=str,
        default="",
        help="post-postfix for default name",
    )
    parser.add_argument(
        "-l",
        "--logdir",
        type=str,
        default="logs",
        help="directory for logging dat shit",
    )
    parser.add_argument(
        "--scale_lr",
        type=str2bool,
        nargs="?",
        const=True,
        default=True,
        help="scale base-lr by ngpu * batch_size * n_accumulate",
    )
    return parser


# Configuration comments moved from main block

def generate_real_to_canonical_comparisons(model, real_images_dir, output_dir="tmp/real", sample_every=5):
    """
    Generate canonical images from real images using the trained sim-to-sim model.

    Args:
        model: Loaded latent diffusion model
        real_images_dir: Directory containing real images
        output_dir: Output directory for results
        sample_every: Process every Nth image (default: 5)
    """
    import glob
    import datetime
    import cv2
    from torchvision import transforms

    print(f"Processing real images from: {real_images_dir}")

    # Get all image files and sample every Nth
    image_files = sorted(glob.glob(os.path.join(real_images_dir, "*.jpg")))
    if not image_files:
        image_files = sorted(glob.glob(os.path.join(real_images_dir, "*.png")))

    sampled_files = image_files[::sample_every]
    print(f"Found {len(image_files)} images, processing {len(sampled_files)} (every {sample_every}th)")

    if not sampled_files:
        print("No images found!")
        return

    # Create output directory
    now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_root = os.path.join(output_dir, now, "real_to_canonical")
    os.makedirs(save_root, exist_ok=True)

    # Load a dummy canonical image from simulation dataset for model input
    dummy_canonical = np.zeros((256, 256, 3), dtype=np.uint8)  # Black dummy image

    # Image preprocessing transforms (match Sim2SimBase exactly)
    from torchvision import transforms as T
    import PIL

    # MATCH TRAINING SETUP: crop_ratio=0.95 + rotation
    # Training config uses: original_size=(480, 640), crop_ratio=0.95, rotation=[-5.0, 5.0]
    # This results in CenterCrop + Resize + Rotation

    print("=== MATCHING TRAINING PREPROCESSING ===")
    print("Training config: crop_ratio=0.95 + rotation [-5.0, 5.0]")

    # Calculate crop size to match training
    original_size = (480, 640)  # Height x Width format
    crop_ratio = 0.95  # Match training config
    crop_h = int(original_size[0] * crop_ratio)  # 480 * 0.95 = 456
    crop_w = int(original_size[1] * crop_ratio)  # 640 * 0.95 = 608

    print(f"Crop size: ({crop_h}, {crop_w})")
    print(f"Image coverage: {crop_ratio*100:.1f}% of original image")

    # Match training transforms: CenterCrop + Resize (skip rotation for deterministic eval)
    torch_transforms = [
        T.CenterCrop(size=(crop_h, crop_w)),  # (456, 608) - match training crop
        T.Resize((256, 256), interpolation=PIL.Image.BICUBIC),  # Same resize as training
        # Note: Skipping rotation for evaluation to ensure deterministic results
    ]

    print(f"Evaluation preprocessing: CenterCrop{(crop_h, crop_w)} -> Resize(256, 256)")
    print("✅ Matching training preprocessing (without rotation for consistency)")

    def preprocess_image(img_array):
        """Preprocess image exactly like Sim2SimBase dataset"""
        # Convert numpy array to torch tensor and rearrange to CHW
        img_tensor = torch.from_numpy(img_array)  # (h, w, c)
        img_tensor = torch.einsum('h w c -> c h w', img_tensor)  # (c, h, w)

        # Apply the exact same transforms as training
        for transform in torch_transforms:
            img_tensor = transform(img_tensor)

        # Convert back to HWC and normalize to [-1, 1]
        img_tensor = torch.einsum('c h w -> h w c', img_tensor)  # (h, w, c)
        img_normalized = (img_tensor / 127.5 - 1.0).float().numpy()

        return img_normalized

    def tensor2img(tensor):
        """Convert tensor to image array"""
        img = torch.clamp(tensor, -1., 1.).detach().float().cpu()
        img = ((img + 1) * 127.5).numpy().transpose(1, 2, 0)  # (c, h, w) -> (h, w, c)
        img = np.clip(0, 255, np.round(img)).astype(np.uint8)
        return img

    # Process each image
    for idx, img_path in enumerate(sampled_files):
        try:
            # Load and preprocess real image
            real_img = Image.open(img_path).convert('RGB')
            real_img_array = np.array(real_img)

            # Preprocess exactly like simulation dataset
            real_img_processed = preprocess_image(real_img_array)
            dummy_img_processed = preprocess_image(dummy_canonical)

            # Create batch (model expects both random_image and canonical_image as numpy arrays)
            batch = {
                "random_image": real_img_processed[np.newaxis, ...],  # Add batch dimension
                "canonical_image": dummy_img_processed[np.newaxis, ...]  # Add batch dimension
            }

            # Convert numpy arrays to tensors for model input (keep HWC format)
            batch_tensors = {}
            for key, value in batch.items():
                # Convert HWC numpy to HWC tensor (model expects HWC and converts internally)
                tensor = torch.from_numpy(value).float()  # (batch, h, w, c)
                batch_tensors[key] = tensor

            # Generate canonical image
            with torch.no_grad():
                logs = model.log_images_(batch_tensors, N=1, ddim_eta=1, ddim_steps=20, dtype=torch.float16)

            # Extract generated image
            generated_tensor = logs["samples"][0]  # First (and only) sample
            generated_img = tensor2img(generated_tensor)

            # Resize real image to match generated image size for comparison
            real_img_resized_for_comparison = cv2.resize(real_img_array, (256, 256), interpolation=cv2.INTER_CUBIC)

            # Create side-by-side comparison
            gap = np.ones((256, 5, 3), dtype=np.uint8) * 255  # White gap
            comparison = np.concatenate([real_img_resized_for_comparison, gap, generated_img], axis=1)

            # Add labels
            import cv2
            labeled_comparison = comparison.copy()
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            color = (255, 255, 255)  # White text
            thickness = 2

            cv2.putText(labeled_comparison, "Real Image", (10, 25), font, font_scale, color, thickness)
            cv2.putText(labeled_comparison, "Generated Canonical", (266, 25), font, font_scale, color, thickness)

            # Save comparison
            img_name = os.path.basename(img_path).split('.')[0]
            output_path = os.path.join(save_root, f"real_to_canonical_{img_name}.jpg")
            imageio.imsave(output_path, labeled_comparison)

            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(sampled_files)} images")

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    print(f"✅ Completed! Results saved in: {save_root}")
    print(f"Processed {len(sampled_files)} images from {real_images_dir}")


def generate_sim_rand_to_cano_comparisons(model, data_root="data_pair", output_dir="tmp/sim", sample_every=10, max_samples=100):
    """
    Generate canonical images from simulation randomized images using the trained sim-to-sim model.
    Creates 3-way comparison: Rand Image | Generated Cano | Ground Truth Cano

    Args:
        model: Loaded latent diffusion model
        data_root: Root directory containing simulation data pairs
        output_dir: Output directory for results
        sample_every: Process every Nth image pair (default: 10)
        max_samples: Maximum number of samples to process (default: 100)
    """
    import datetime
    import cv2
    from ldm.data.sim2sim import Sim2SimBase

    print(f"Processing simulation data from: {data_root}")

    # Load the dataset to get proper preprocessing
    len_file = os.path.join(data_root, "cnt.pkl")
    if not os.path.exists(len_file):
        print(f"Error: cnt.pkl not found at {len_file}")
        return

    # Create dataset instance to use same preprocessing as training
    dataset = Sim2SimBase(
        len_file=len_file,
        data_root=data_root,
        split="val",  # Use validation split for evaluation
        original_size=[480, 640],
        crop_ratio=0.95,
        out_size=[256, 256]
    )

    print(f"Dataset loaded with {len(dataset)} samples")

    # Sample indices
    total_samples = min(len(dataset), max_samples)
    indices = list(range(0, len(dataset), sample_every))[:total_samples]
    print(f"Processing {len(indices)} samples (every {sample_every}th, max {max_samples})")

    # Create output directory
    now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_root = os.path.join(output_dir, now, "sim_rand_to_cano")
    os.makedirs(save_root, exist_ok=True)

    def tensor2img(tensor):
        """Convert tensor to image array"""
        img = torch.clamp(tensor, -1., 1.).detach().float().cpu()
        img = ((img + 1) * 127.5).numpy().transpose(1, 2, 0)  # (c, h, w) -> (h, w, c)
        img = np.clip(0, 255, np.round(img)).astype(np.uint8)
        return img

    def numpy2img(img_array):
        """Convert normalized numpy array [-1, 1] to image array [0, 255]"""
        img = np.clip(img_array, -1., 1.)
        img = ((img + 1) * 127.5).astype(np.uint8)
        return img

    # Process each sample
    for idx, data_idx in enumerate(indices):
        try:
            # Get data sample (already preprocessed by dataset)
            sample = dataset[data_idx]
            rand_img_normalized = sample["random_image"]  # Shape: (H, W, C), range [-1, 1]
            cano_gt_normalized = sample["canonical_image"]  # Shape: (H, W, C), range [-1, 1]

            # Convert to images for display
            rand_img = numpy2img(rand_img_normalized)
            cano_gt_img = numpy2img(cano_gt_normalized)

            # Create batch for model input (add batch dimension)
            batch = {
                "random_image": rand_img_normalized[np.newaxis, ...],  # (1, H, W, C)
                "canonical_image": cano_gt_normalized[np.newaxis, ...]  # (1, H, W, C)
            }

            # Convert to tensors for model
            batch_tensors = {}
            for key, value in batch.items():
                tensor = torch.from_numpy(value).float()
                batch_tensors[key] = tensor

            # Generate canonical image using the model
            with torch.no_grad():
                logs = model.log_images_(batch_tensors, N=1, ddim_eta=1, ddim_steps=20, dtype=torch.float16)

            # Extract generated image
            generated_tensor = logs["samples"][0]  # First (and only) sample
            generated_cano_img = tensor2img(generated_tensor)

            # Create 3-way comparison: Rand | Generated Cano | Ground Truth Cano
            gap = np.ones((256, 5, 3), dtype=np.uint8) * 255  # White gap
            comparison = np.concatenate([
                rand_img, gap,
                generated_cano_img, gap,
                cano_gt_img
            ], axis=1)

            # Add labels
            labeled_comparison = comparison.copy()
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            color = (0, 0, 0)  # Black text
            thickness = 1

            cv2.putText(labeled_comparison, "Rand Sim", (10, 15), font, font_scale, color, thickness)
            cv2.putText(labeled_comparison, "Generated Cano", (271, 15), font, font_scale, color, thickness)
            cv2.putText(labeled_comparison, "Ground Truth Cano", (532, 15), font, font_scale, color, thickness)

            # Save comparison
            output_path = os.path.join(save_root, f"sim_comparison_{data_idx:06d}.jpg")
            imageio.imsave(output_path, labeled_comparison)

            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(indices)} samples")

        except Exception as e:
            print(f"Error processing sample {data_idx}: {e}")
            continue

    print(f"✅ Completed! Results saved in: {save_root}")
    print(f"Processed {len(indices)} simulation samples from {data_root}")


def main():
    """Main evaluation function for simulation dataset"""
    # Parse arguments for simulation evaluation
    parser = get_parser()
    parser.add_argument(
        "--sim-eval",
        action="store_true",
        help="Run simulation rand to cano evaluation"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data_pair",
        help="Root directory containing simulation data pairs"
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=10,
        help="Process every Nth sample"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Maximum number of samples to process"
    )

    opt, _ = parser.parse_known_args()

    if opt.sim_eval:
        # Load model for simulation evaluation
        if not opt.resume:
            print("Error: --resume checkpoint path is required for simulation evaluation")
            return

        checkpoint_path = opt.resume

        # Load model config
        config = None
        config_path = os.path.join(os.path.dirname(checkpoint_path), "..", "configs")
        if os.path.isdir(config_path):
            cfgs = [f for f in os.listdir(config_path) if f.endswith('.yaml')]
            if cfgs:
                config = OmegaConf.load(os.path.join(config_path, cfgs[0]))

        # Fallback: allow explicit --base config when no adjacent config is found
        if config is None and getattr(opt, "base", None):
            try:
                base_cfg = opt.base[0] if isinstance(opt.base, (list, tuple)) else opt.base
                config = OmegaConf.load(base_cfg)
                print(f"Loaded config from --base: {base_cfg}")
            except Exception as e:
                print(f"Failed to load --base config: {e}")

        if config is None:
            print("Could not find config file. Please pass one via --base <config.yaml>.")
            return

        # Instantiate and load checkpoint
        model = instantiate_from_config(config.model)
        model = model.load_from_checkpoint(checkpoint_path, **config.model.params)

        # Setup model for inference
        use_fp16 = True
        dtype = torch.float16
        if use_fp16:
            model.model.diffusion_model.dtype = dtype
            model.to(dtype)

        model.cuda()
        model.eval()

        # Run simulation evaluation
        generate_sim_rand_to_cano_comparisons(
            model,
            data_root=opt.data_root,
            sample_every=opt.sample_every,
            max_samples=opt.max_samples
        )
    else:
        print("Use --sim-eval flag to run simulation evaluation")
        print("Example: python eval.py --sim-eval --resume path/to/checkpoint.ckpt")


def run_real_image_processing():
    """Process real images to generate canonical versions"""
    real_images_dir = "/nvme_data/wangyukun/homebot-main/data_raw_converted/pick_grape/episode_50/cam_1"
    #checkpoint_path = "logs/2025-08-11T14-09-32_sim2sim-kl-8/checkpoints/epoch=000005.ckpt" 
    checkpoint_path = "logs/2025-08-11T14-09-32_sim2sim-kl-8/checkpoints/last.ckpt"

    # Load model
    config_path = os.path.join(os.path.dirname(checkpoint_path), "..", "configs")
    config_files = [f for f in os.listdir(config_path) if f.endswith('.yaml')]
    if config_files:
        config = OmegaConf.load(os.path.join(config_path, config_files[0]))
        model = instantiate_from_config(config.model)
        model = model.load_from_checkpoint(checkpoint_path, **config.model.params)

        # Setup model for inference
        use_fp16 = True
        dtype = torch.float16
        if use_fp16:
            model.model.diffusion_model.dtype = dtype
            model.to(dtype)

        model.cuda()
        model.eval()

        # Run real image processing
        generate_real_to_canonical_comparisons(model, real_images_dir)
    else:
        print("Could not find config file!")


if __name__ == "__main__":
    if len(sys.argv) > 1 and "--real-images" in sys.argv:
        run_real_image_processing()
    else:
        main()
