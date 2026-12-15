import os
import random
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFile
import numpy as np
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from utils.tools import create_mask

ImageFile.LOAD_TRUNCATED_IMAGES = True
VALID_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

class InpaintingDataset(Dataset):
    """
    Dataset loader for visual completion / inpainting.
    Supports file list (.flist), directories of images, and procedural/external masks.
    """
    def __init__(self, img_source, mask_source=None, input_size=256, mask_type=3,
                 augment=True, training=True, crop_resize=False):
        super().__init__()
        self.input_size = input_size
        self.mask_type = mask_type
        self.augment = augment
        self.training = training
        self.crop_resize = crop_resize

        self.image_files = self._load_flist(img_source)
        self.mask_files = self._load_flist(mask_source) if mask_source else []

    def _load_flist(self, source):
        if not source:
            return []
        if isinstance(source, list):
            return source
        if isinstance(source, str):
            source = os.path.expanduser(source)
            if not os.path.exists(source):
                # Try resolving relative to repo root, user home (e.g. JupyterLab root), or parent workspace
                repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                clean_path = source.lstrip('.').lstrip('/\\')
                rel_from_root = source.lstrip('/\\')
                candidates = [
                    os.path.join(repo_root, clean_path),
                    os.path.expanduser(os.path.join('~', rel_from_root)),
                    os.path.join(os.path.dirname(repo_root), rel_from_root),
                    os.path.join(os.path.dirname(os.path.dirname(repo_root)), rel_from_root),
                ]
                for candidate in candidates:
                    if os.path.exists(candidate):
                        print(f"[Dataset] Resolved '{source}' -> '{candidate}'", flush=True)
                        source = candidate
                        break
        if os.path.isfile(source):
            if source.endswith('.flist') or source.endswith('.txt'):
                with open(source, 'r', encoding='utf-8') as f:
                    lines = [l.strip() for l in f.readlines() if l.strip()]
                return lines
            else:
                return [source]
        elif os.path.isdir(source):
            print(f"[Dataset] Scanning directory '{source}'...", flush=True)
            files = []
            for root, dirs, filenames in os.walk(source):
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                for fname in filenames:
                    if fname.startswith('.'):
                        continue
                    if os.path.splitext(fname)[1].lower() in VALID_IMAGE_EXTS:
                        files.append(os.path.join(root, fname))
                        if len(files) % 250000 == 0:
                            print(f"[Dataset] Indexed {len(files):,} images so far...", flush=True)
            files.sort()
            print(f"[Dataset] Found {len(files):,} images in '{source}'", flush=True)
            return files
        return []

    def _resize_and_crop(self, img, mask=None):
        """
        Resizes image either directly (square datasets like CelebA-HQ) or by scaling
        the shorter side to input_size and cropping (aspect-preserving for Places2).
        """
        if self.input_size <= 0:
            return img, mask

        if self.crop_resize:
            w, h = img.size
            if min(w, h) != self.input_size:
                img = TF.resize(img, self.input_size, interpolation=TF.InterpolationMode.BILINEAR)
            if mask is not None:
                # Match resized image dimensions exactly before synchronized cropping
                rw, rh = img.size
                if mask.size != (rw, rh):
                    mask = TF.resize(mask, [rh, rw], interpolation=TF.InterpolationMode.NEAREST)

            if self.training:
                i, j, th, tw = T.RandomCrop.get_params(img, output_size=(self.input_size, self.input_size))
                img = TF.crop(img, i, j, th, tw)
                if mask is not None:
                    mask = TF.crop(mask, i, j, th, tw)
            else:
                img = TF.center_crop(img, [self.input_size, self.input_size])
                if mask is not None:
                    mask = TF.center_crop(mask, [self.input_size, self.input_size])
        else:
            img = TF.resize(img, [self.input_size, self.input_size])
            if mask is not None:
                mask = TF.resize(mask, [self.input_size, self.input_size], interpolation=TF.InterpolationMode.NEAREST)

        return img, mask

    def __len__(self):
        if len(self.image_files) == 0:
            # Return enough synthetic samples so DataLoader never drops to 0 batches with drop_last=True
            return 100
        return len(self.image_files)

    def _generate_procedural_mask(self, h, w):
        """Generates synthetic irregular brush strokes and random block holes."""
        mask = np.zeros((h, w), dtype=np.float32)
        
        # 1. Random block mask
        if random.random() > 0.5:
            bw = random.randint(w // 4, w // 2)
            bh = random.randint(h // 4, h // 2)
            bx = random.randint(0, w - bw)
            by = random.randint(0, h - bh)
            mask[by:by + bh, bx:bx + bw] = 1.0

        # 2. Random irregular strokes
        num_strokes = random.randint(4, 12)
        from PIL import ImageDraw
        pil_mask = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
        draw = ImageDraw.Draw(pil_mask)

        for _ in range(num_strokes):
            x1, y1 = random.randint(0, w), random.randint(0, h)
            x2, y2 = random.randint(0, w), random.randint(0, h)
            width = random.randint(8, 28)
            draw.line([(x1, y1), (x2, y2)], fill=255, width=width)
            draw.ellipse([x1 - width // 2, y1 - width // 2, x1 + width // 2, y1 + width // 2], fill=255)

        mask = np.array(pil_mask, dtype=np.float32) / 255.0
        mask = (mask > 0.5).astype(np.float32)
        return mask

    def __getitem__(self, index):
        # Fallback if no images are present: generate a synthetic color pattern
        if len(self.image_files) == 0:
            synthetic_img = torch.rand(3, self.input_size, self.input_size)
            synthetic_mask = torch.from_numpy(self._generate_procedural_mask(self.input_size, self.input_size)).unsqueeze(0)
            return synthetic_img, synthetic_mask

        max_retries = 10
        cur_idx = index
        img = None
        mask = None

        for attempt in range(max_retries):
            img_path = self.image_files[cur_idx % len(self.image_files)]
            try:
                with Image.open(img_path) as im:
                    img = im.convert('RGB')
                if len(self.mask_files) > 0:
                    mask_path = self.mask_files[cur_idx % len(self.mask_files)]
                    with Image.open(mask_path) as m_im:
                        mask = m_im.convert('L')
                else:
                    mask = None
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(f"[Dataset] Failed to load image after {max_retries} attempts (last: {img_path}): {e}")
                print(f"[Dataset] Warning: skipping unreadable image '{img_path}' ({e})", flush=True)
                cur_idx = random.randint(0, len(self.image_files) - 1)

        # Resize (and crop if PRESERVE_ASPECT_CROP / crop_resize is enabled)
        img, mask = self._resize_and_crop(img, mask)

        # Augmentation
        if self.augment and self.training and random.random() > 0.5:
            img = TF.hflip(img)
            if mask is not None:
                mask = TF.hflip(mask)

        # To tensor
        img_tensor = TF.to_tensor(img)  # [3, H, W] in [0, 1]

        if mask is not None:
            mask_tensor = TF.to_tensor(mask)  # [1, H, W] in [0, 1]
            mask_tensor = (mask_tensor > 0.5).float()
        else:
            h, w = img_tensor.shape[1], img_tensor.shape[2]
            mask_np = self._generate_procedural_mask(h, w)
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).float()

        return img_tensor, mask_tensor
