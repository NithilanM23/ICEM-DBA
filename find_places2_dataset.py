"""
Automatically searches the GPU server for a downloaded Places2 / Places365 dataset,
identifies train/val directories, generates .flist files (or writes direct paths),
and populates configs/config_places2.yml.

Usage:
    python find_places2_dataset.py
    python find_places2_dataset.py --search_root /data /mnt --auto
    python find_places2_dataset.py --direct_path   # Paste folder path directly instead of .flist
"""
import os
import sys
import argparse

from prepare_places2_flist import (
    VALID_IMAGE_EXTS,
    build_places2_flists,
    update_places2_config,
)

SKIP_DIR_NAMES = {
    '.git', '.cache', '__pycache__', 'node_modules', '.venv', 'venv', 'env',
    'proc', 'sys', 'dev', 'run', 'tmp', 'boot', 'snap', 'lost+found',
    'usr', 'lib', 'lib64', 'etc', 'bin', 'sbin', 'var',
    'Windows', 'Program Files', 'Program Files (x86)', '$Recycle.Bin',
}

PLACES_NAME_HINTS = (
    'places2', 'places365', 'places_365', 'places-365', 'places_standard',
    'places365_standard', 'data_256', 'data_large', 'train_256', 'val_256', 'val_large'
)

TRAIN_SUBDIR_NAMES = ('data_256', 'train_256', 'train_large', 'data_large', 'train', 'images')
VAL_SUBDIR_NAMES = ('val_256', 'val_large', 'val', 'validation', 'test_256', 'test')


def quick_has_images(directory, sample_limit=25):
    """Fast bounded check returning sample count (up to sample_limit) and detected .tar archives."""
    img_count = 0
    tar_files = []
    if not os.path.isdir(directory):
        return 0, tar_files

    try:
        for root, dirs, files in os.walk(directory):
            dirs[:] = [d for d in dirs if d not in SKIP_DIR_NAMES and not d.startswith('.')]
            for f in files:
                lower = f.lower()
                if os.path.splitext(lower)[1] in VALID_IMAGE_EXTS:
                    img_count += 1
                    if img_count >= sample_limit:
                        return img_count, tar_files
                elif lower.endswith(('.tar', '.tar.gz', '.tgz', '.zip')):
                    if 'place' in lower or '256' in lower or 'val' in lower or 'train' in lower:
                        tar_files.append(os.path.join(root, f))
    except PermissionError:
        pass
    return img_count, tar_files


def inspect_candidate_root(root_path):
    """Checks a candidate Places2 directory for train/val subdirs or raw images."""
    root_path = os.path.abspath(root_path)
    entries = {}
    try:
        for name in os.listdir(root_path):
            full = os.path.join(root_path, name)
            if os.path.isdir(full):
                entries[name.lower()] = full
    except PermissionError:
        return None

    train_dir = None
    for name in TRAIN_SUBDIR_NAMES:
        if name in entries:
            cnt, _ = quick_has_images(entries[name], sample_limit=5)
            if cnt > 0:
                train_dir = entries[name]
                break

    val_dir = None
    for name in VAL_SUBDIR_NAMES:
        if name in entries:
            cnt, _ = quick_has_images(entries[name], sample_limit=5)
            if cnt > 0:
                val_dir = entries[name]
                break

    # If candidate itself IS the split folder (e.g. data_256 or train directly)
    if train_dir is None:
        if lower_root_exact := os.path.basename(root_path).lower():
            if lower_root_exact in VAL_SUBDIR_NAMES:
                # Ignore standalone val folders when a sibling train folder exists
                return None
        cnt, tars = quick_has_images(root_path, sample_limit=25)
        if cnt > 0:
            train_dir = root_path
            parent_dir = os.path.dirname(root_path)
            if os.path.isdir(parent_dir):
                try:
                    for sibling in os.listdir(parent_dir):
                        sib_path = os.path.join(parent_dir, sibling)
                        if sibling.lower() in VAL_SUBDIR_NAMES and os.path.isdir(sib_path):
                            v_cnt, _ = quick_has_images(sib_path, sample_limit=5)
                            if v_cnt > 0:
                                val_dir = sib_path
                                root_path = parent_dir
                                break
                except PermissionError:
                    pass
        elif tars:
            return {'root': root_path, 'train_dir': None, 'val_dir': None, 'tars': tars, 'score': 1}
        else:
            return None

    score = 10
    lower_root = os.path.basename(root_path).lower()
    if 'place' in lower_root:
        score += 10
    if val_dir:
        score += 5
    # Prefer parent container folder over child folder when both appear
    if lower_root in ('data_256', 'data_large', 'train', 'train_256') and val_dir is None:
        score -= 3

    return {
        'root': root_path,
        'train_dir': train_dir,
        'val_dir': val_dir,
        'tars': [],
        'score': score,
    }


def discover_places2_candidates(search_roots, max_depth=4):
    """Searches candidate roots up to max_depth for Places2 / Places365 directories."""
    raw_matches = []
    visited = set()

    for base in search_roots:
        base = os.path.abspath(os.path.expanduser(base))
        if not os.path.isdir(base) or base in visited:
            continue
        visited.add(base)
        base_depth = base.rstrip(os.sep).count(os.sep)

        try:
            for root, dirs, files in os.walk(base):
                depth = root.rstrip(os.sep).count(os.sep) - base_depth
                dirs[:] = [
                    d for d in dirs
                    if d not in SKIP_DIR_NAMES and not d.startswith('.')
                ]
                name_lower = os.path.basename(root).lower()
                if any(hint in name_lower for hint in PLACES_NAME_HINTS):
                    # If this folder wraps another Places subfolder (e.g. /data/places2/places365_standard),
                    # keep descending into the nested folder instead of treating the outer wrapper as raw images.
                    has_nested_places = any(
                        any(hint in d.lower() for hint in PLACES_NAME_HINTS)
                        for d in dirs
                    )
                    if not has_nested_places:
                        raw_matches.append(root)
                        # Do not descend inside a matched dataset tree (avoids scanning 365 class folders)
                        dirs[:] = []
                        continue
                if depth >= max_depth:
                    dirs[:] = []
        except PermissionError:
            continue

    candidates = []
    seen_train_dirs = set()
    for path in raw_matches:
        info = inspect_candidate_root(path)
        if info is None:
            continue
        key = info['train_dir'] or info['root']
        if key not in seen_train_dirs:
            seen_train_dirs.add(key)
            candidates.append(info)

    candidates.sort(key=lambda c: c['score'], reverse=True)
    return candidates


def get_default_search_roots():
    roots = [
        os.path.expanduser('~'),
        os.path.expanduser('~/datasets'),
        os.path.expanduser('~/data'),
        os.path.abspath('..'),
    ]
    if os.name != 'nt':
        roots.extend(['/data', '/datasets', '/mnt', '/srv', '/scratch', '/workspace', '/home', '/opt', '/'])
    return roots


def parse_args():
    parser = argparse.ArgumentParser(description="Search for downloaded Places2 dataset and configure configs/config_places2.yml")
    parser.add_argument('--search_root', nargs='*', default=None, help='Specific directories to search')
    parser.add_argument('--max_depth', type=int, default=4, help='Max directory search depth (default: 4)')
    parser.add_argument('--config', type=str, default='./configs/config_places2.yml', help='Places2 config YAML path')
    parser.add_argument('--out_dir', type=str, default='./data', help='Directory for generated .flist files')
    parser.add_argument('--auto', action='store_true', help='Automatically pick top candidate without prompting')
    parser.add_argument('--direct_path', action='store_true',
                        help='Paste train/val folder paths directly into config YAML instead of generating .flist files')
    parser.add_argument('--dry_run', action='store_true', help='Only print discovered dataset paths without writing files')
    return parser.parse_args()


def main():
    args = parse_args()
    roots = args.search_root if args.search_root else get_default_search_roots()

    print("=" * 68)
    print("  Searching for Places2 / Places365 Dataset...")
    print("=" * 68)
    candidates = discover_places2_candidates(roots, max_depth=args.max_depth)

    if not candidates:
        print("[Not Found] Could not locate an extracted Places2/Places365 folder.")
        print("            Re-run with explicit base folder, e.g.:")
        print("            python find_places2_dataset.py --search_root /your/server/path")
        print("            Or run directly once you know the folder:")
        print("            python prepare_places2_flist.py --train_dir /path/to/train --val_dir /path/to/val")
        sys.exit(1)

    ready = [c for c in candidates if c['train_dir'] is not None]
    archives_only = [c for c in candidates if c['train_dir'] is None and c['tars']]

    if not ready and archives_only:
        print("[Notice] Found Places2 archives that appear not yet extracted:")
        for c in archives_only:
            print(f"  - Root: {c['root']}")
            for t in c['tars'][:5]:
                print(f"      Archive: {t}")
        print("Please extract the .tar archive(s) first (e.g. tar -xf ...), then re-run this script.")
        sys.exit(1)

    print(f"[Found] {len(ready)} candidate dataset location(s):")
    for idx, c in enumerate(ready, start=1):
        print(f"  [{idx}] Root : {c['root']}")
        print(f"      Train: {c['train_dir']}")
        print(f"      Val  : {c['val_dir'] or '(none detected - will hold out 2,000 samples from train)'}")

    if args.dry_run:
        print("\n[Dry Run] No files or configs modified.")
        return

    chosen = ready[0]
    if len(ready) > 1 and not args.auto:
        choice = input(f"\nSelect dataset [1-{len(ready)}] (default 1): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(ready):
            chosen = ready[int(choice) - 1]

    print(f"\n[Selected] Root: {chosen['root']}")
    if args.direct_path:
        update_places2_config(
            config_path=args.config,
            dataset_root=chosen['root'].replace('\\', '/'),
            train_flist=chosen['train_dir'].replace('\\', '/'),
            val_flist=(chosen['val_dir'].replace('\\', '/') if chosen['val_dir'] else ""),
        )
    else:
        build_places2_flists(
            train_dir=chosen['train_dir'],
            val_dir=chosen['val_dir'],
            out_dir=args.out_dir,
            config_path=args.config,
            dataset_root=chosen['root'],
        )

    print("\n[Ready] Start Places2 training with:")
    print(f"        python train.py --config {args.config}")


if __name__ == '__main__':
    main()
