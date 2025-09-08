import os
import shutil
import pickle
import glob
from tqdm import tqdm
import argparse

def transform_data(source_dir, dest_dir, clean=False):
    """
    Transforms the data_pair_real2sim dataset structure to match the data_pair structure.
    - Renames pair_i to seed_i
    - Creates ep_0 subdirectory
    - Renames env_real... to env_rand...
    - Renames env_sim... to env_cano...
    - Creates a cnt.pkl file with the lengths of each episode.
    """
    if clean and os.path.exists(dest_dir):
        print(f"Cleaning destination directory: {dest_dir}")
        shutil.rmtree(dest_dir)
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    pair_dirs = sorted(
        glob.glob(os.path.join(source_dir, 'pair_*')),
        key=lambda x: int(os.path.basename(x).split('_')[1])
    )

    counts = []

    for pair_dir in tqdm(pair_dirs, desc="Transforming data"):
        pair_num = int(os.path.basename(pair_dir).split('_')[1])

        # Collect real/sim files and match by original step index
        real_paths = glob.glob(os.path.join(pair_dir, 'env_real_cam_third_step_*.jpg'))
        sim_paths = glob.glob(os.path.join(pair_dir, 'env_sim_cam_third_step_*.jpg'))

        def extract_step(p):
            try:
                return int(os.path.basename(p).split('_')[-1].split('.')[0])
            except Exception:
                return None

        real_map = {extract_step(p): p for p in real_paths if extract_step(p) is not None}
        sim_map = {extract_step(p): p for p in sim_paths if extract_step(p) is not None}

        common_steps = sorted(set(real_map.keys()) & set(sim_map.keys()))
        if not common_steps:
            print(f"Warning: No matching real/sim steps in {pair_dir}; skipping.")
            counts.append(0)
            continue

        # Create destination directory structure only for valid pairs
        dest_seed_dir = os.path.join(dest_dir, f'seed_{pair_num}', 'ep_0')
        os.makedirs(dest_seed_dir, exist_ok=True)

        # Renumber to contiguous indices and rename to step_{k*10}.jpg as expected by loader
        for k, step in enumerate(common_steps):
            src_real = real_map[step]
            src_sim = sim_map[step]
            dst_real = os.path.join(dest_seed_dir, f"env_rand_cam_third_step_{k*10}.jpg")
            dst_sim = os.path.join(dest_seed_dir, f"env_cano_cam_third_step_{k*10}.jpg")
            shutil.copy(src_real, dst_real)
            shutil.copy(src_sim, dst_sim)

        # cnt entry should be last_step + 1 to make (length-1)//10 + 1 == n
        n = len(common_steps)
        counts.append(((n - 1) * 10 + 1) if n > 0 else 0)

    # Save the counts file
    with open(os.path.join(dest_dir, 'cnt.pkl'), 'wb') as f:
        pickle.dump(counts, f)

    print(f"Transformation complete. Transformed {len(pair_dirs)} pairs.")
    print(f"New dataset created at: {dest_dir}")
    print(f"cnt.pkl created with {len(counts)} entries.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Transform real2sim dataset format.")
    parser.add_argument('--source', type=str, default='data_pair_real2sim', help='Source directory of the dataset to transform.')
    parser.add_argument('--destination', type=str, default='data_pair_real2sim_transformed', help='Destination directory for the transformed dataset.')
    parser.add_argument('--clean', action='store_true', help='Clean destination directory before transforming.')
    args = parser.parse_args()

    transform_data(args.source, args.destination, clean=args.clean)
