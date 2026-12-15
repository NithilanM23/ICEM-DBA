"""
Fast single-pass indexer for Places2 / Places365 datasets.
Generates train_places2.flist and val_places2.flist in ./data/ and updates configs/config_places2.yml.

Usage:
    python prepare_places2_flist.py --train_dir /path/to/places2/train --val_dir /path/to/places2/val
"""
import os
import re
import time
import argparse

VALID_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def scan_images(root_dir, progress_every=100000):
    """Scans a directory tree once with os.walk and returns sorted absolute image paths."""
    root_dir = os.path.abspath(os.path.expanduser(root_dir))
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Directory does not exist: {root_dir}")

    t0 = time.time()
    image_paths = []
    for current_root, dirs, filenames in os.walk(root_dir):
        # Skip hidden directories in-place
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for fname in filenames:
            if fname.startswith('.'):
                continue
            if os.path.splitext(fname)[1].lower() in VALID_IMAGE_EXTS:
                image_paths.append(os.path.join(current_root, fname))
                if progress_every and len(image_paths) % progress_every == 0:
                    print(f"  [Scan] Indexed {len(image_paths):,} images so far ({time.time() - t0:.1f}s)...", flush=True)

    image_paths.sort()
    print(f"  [Scan] Completed '{root_dir}': {len(image_paths):,} images in {time.time() - t0:.2f}s")
    return image_paths


def write_flist(paths, output_file):
    """Writes image paths to a .flist file (one path per line)."""
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for p in paths:
            f.write(p + '\n')
    print(f"  [Flist] Wrote {len(paths):,} paths -> {output_file}")


def update_places2_config(config_path, dataset_root=None, train_flist=None, val_flist=None):
    """
    Updates DATASET_ROOT, TRAIN_IMAGE_FLIST, and TEST_IMAGE_FLIST in configs/config_places2.yml
    while preserving existing YAML comments and formatting.
    """
    if not config_path or not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    replacements = {}
    if dataset_root is not None:
        replacements['DATASET_ROOT'] = f'DATASET_ROOT: "{dataset_root}"'
    if train_flist is not None:
        replacements['TRAIN_IMAGE_FLIST'] = f'TRAIN_IMAGE_FLIST: "{train_flist}"'
    if val_flist is not None:
        replacements['TEST_IMAGE_FLIST'] = f'TEST_IMAGE_FLIST: "{val_flist}"'

    updated_keys = set()
    new_lines = []
    for line in lines:
        matched = False
        for key, new_val in replacements.items():
            m = re.match(rf'^({key}\s*:[^#\n]*)(#.*)?$', line.rstrip('\r\n'))
            if m:
                comment = f"  {m.group(2)}" if m.group(2) else ""
                new_lines.append(f"{new_val}{comment}\n")
                updated_keys.add(key)
                matched = True
                break
        if not matched:
            new_lines.append(line)

    for key, new_val in replacements.items():
        if key not in updated_keys:
            new_lines.append(f"{new_val}\n")

    with open(config_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)

    print(f"  [Config] Updated {config_path}:")
    for key in ('DATASET_ROOT', 'TRAIN_IMAGE_FLIST', 'TEST_IMAGE_FLIST'):
        if key in replacements:
            print(f"           {replacements[key]}")


def build_places2_flists(train_dir, val_dir=None, out_dir='./data', val_holdout=2000,
                         config_path='./configs/config_places2.yml', dataset_root=None):
    """Generates train_places2.flist / val_places2.flist and optionally updates config YAML."""
    train_paths = scan_images(train_dir)
    if len(train_paths) == 0:
        raise RuntimeError(f"No valid images found under training directory: {train_dir}")

    if val_dir and os.path.isdir(os.path.expanduser(val_dir)):
        val_paths = scan_images(val_dir)
    else:
        val_paths = []

    # Fallback split if no dedicated validation folder was provided/found
    if len(val_paths) == 0 and len(train_paths) > val_holdout > 0:
        step = max(1, len(train_paths) // val_holdout)
        val_indices = set(range(0, len(train_paths), step)[:val_holdout])
        val_paths = [p for idx, p in enumerate(train_paths) if idx in val_indices]
        train_paths = [p for idx, p in enumerate(train_paths) if idx not in val_indices]
        print(f"  [Split] No separate val directory provided; held out {len(val_paths):,} validation images evenly from train.")

    train_flist_path = os.path.join(out_dir, 'train_places2.flist')
    val_flist_path = os.path.join(out_dir, 'val_places2.flist')
    write_flist(train_paths, train_flist_path)
    if len(val_paths) > 0:
        write_flist(val_paths, val_flist_path)

    if config_path and os.path.exists(config_path):
        root_val = dataset_root if dataset_root else os.path.abspath(os.path.expanduser(train_dir))
        train_cfg_val = train_flist_path.replace('\\', '/')
        val_cfg_val = val_flist_path.replace('\\', '/') if len(val_paths) > 0 else ""
        update_places2_config(
            config_path=config_path,
            dataset_root=root_val.replace('\\', '/'),
            train_flist=train_cfg_val,
            val_flist=val_cfg_val,
        )

    return train_flist_path, val_flist_path, len(train_paths), len(val_paths)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate .flist indexes for Places2 / Places365 dataset")
    parser.add_argument('--train_dir', type=str, required=True, help='Path to Places2 training images root')
    parser.add_argument('--val_dir', type=str, default=None, help='Optional path to Places2 validation images root')
    parser.add_argument('--dataset_root', type=str, default=None, help='Optional top-level Places2 root path for config metadata')
    parser.add_argument('--out_dir', type=str, default='./data', help='Output directory for .flist files (default: ./data)')
    parser.add_argument('--val_holdout', type=int, default=2000, help='Validation holdout count if --val_dir is not provided')
    parser.add_argument('--config', type=str, default='./configs/config_places2.yml', help='Config YAML to update')
    parser.add_argument('--no_update_config', action='store_true', help='Skip updating config_places2.yml')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = None if args.no_update_config else args.config
    build_places2_flists(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        out_dir=args.out_dir,
        val_holdout=args.val_holdout,
        config_path=cfg,
        dataset_root=args.dataset_root,
    )


if __name__ == '__main__':
    main()
