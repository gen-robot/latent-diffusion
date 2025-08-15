
import numpy as np
import os
import sapien.core as sapien
import torch
import imageio
import pickle
from homebot_sapien.utils.math import wrap_to_pi, euler2quat, quat2euler, mat2euler, get_pose_from_rot_pos

# usage: python3 /nvme_data/transfer/wangyukun/homebot/homebot_sapien/collect/collect_pair_real.py

def convert_pose_to_array(pose: sapien.Pose):
    """
    将 sapien.Pose 转换为 (7,) 数组：前三个为位置信息，后四个为四元数表示旋转
    """
    return np.concatenate([pose.p, pose.q])

def print_failed_episode_debug_info(model_id, phase_transition_history):
    """Print compact debug info for failed episodes - basic info only."""
    print(f"❌ {model_id[1]} | Phases: {' -> '.join([t.split(': Phase ')[1] for t in phase_transition_history]) if phase_transition_history else 'N/A'}")

def collect_rand_and_cano_data():
    """
    Collect paired data for sim2sim mapping model training.
    Each sample contains a randomized/augmented image and corresponding canonical image.

    Original data structure maintained:
    - Images saved as: env_{env_key}_cam_{cam}_step_{frame_id}.jpg
    - Frame counts saved as: cnt.pkl
    - Videos for first few seeds
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ##### need to be set #######
    name = "along"  # "side"
    save_dir = os.path.join("tmp", "sim2sim", name)  # paired data directory
    num_seeds = 10000
    steps_per_obj = 250
    num_vid = 40
    ##########################

    if name == "along":
        from homebot_sapien.env.pick_and_place_panda_along import PickAndPlaceEnv
    elif name == "side":
        from homebot_sapien.env.pick_and_place_panda_side import PickAndPlaceEnv

    rand_pick_env = PickAndPlaceEnv(
        use_gui=False,
        device=device,
        obs_keys=(),
        domain_randomize=True,
        canonical=False
    )

    cano_pick_env = PickAndPlaceEnv(
        use_gui=False,
        device=device,
        obs_keys=(),
        domain_randomize=True,
        canonical=True
    )

    envs = {
        "rand": rand_pick_env,
        "cano": cano_pick_env,
    }
    cameras = ["third"]

    os.makedirs(save_dir, exist_ok=True)

    cnt_list = []

    from tqdm import tqdm

    for seed in tqdm(range(num_seeds)):
        for idx, (env_key, env) in enumerate(envs.items()):
            env.reset(seed=seed)

            random_state = np.random.RandomState(seed=seed)

            if seed < num_vid:
                video_path = os.path.join("tmp", "sim2sim", "test")
                os.makedirs(video_path, exist_ok=True)
                video_writer = {cam: imageio.get_writer(
                    os.path.join(video_path, f"seed_{seed}_env_{env_key}_cam_{cam}.mp4"),
                    fps=10,
                    format="FFMPEG",
                    codec="h264",
                ) for cam in cameras}

            model_id_list = list(env.objs.keys())
            random_state.shuffle(model_id_list)

            frame_id = 0
            success_list = []

            for ep_id, model_id in enumerate(model_id_list):
                success = False
                ep_frame_start = frame_id

                try:
                    ep_path = os.path.join(save_dir, f"seed_{seed}", f"ep_{ep_id}")
                    os.makedirs(ep_path, exist_ok=True)

                    goal_q_rand = random_state.uniform(-0.5, 0.5)

                    prev_privileged_obs = None
                    for step in range(steps_per_obj):

                        action, done, _ = env.expert_action(
                            noise_scale=0.2, obj_id=model_id,
                            goal_obj_pose=sapien.Pose(
                                p=env.storage_box.get_pose().p,
                                q=euler2quat(np.array([0, 0, goal_q_rand]))
                            )
                        )
                        _, _, _, _, _ = env.step(action)

                        # Check for success when done
                        if done:
                            p = env.objs[model_id]["actor"].get_pose().p
                            if env._is_in_storage_box(p):
                                success = True
                                print(f"✅ Episode seed_{seed}_ep_{ep_id} ({model_id[1]}) SUCCESS - Object at {p[:2]}")
                                break
                            else:
                                print(f"❌ Episode seed_{seed}_ep_{ep_id} ({model_id[1]}) FAILED - Object at {p[:2]}")
                                break

                        # rgb_images = env.render_all()
                        if frame_id % 10 == 0:
                            world_tcp_pose = env._get_tcp_pose()
                            gripper_width = env._get_gripper_width()
                            privileged_obs = np.concatenate(
                                [
                                    world_tcp_pose.p,
                                    world_tcp_pose.q,
                                    [gripper_width],
                                ]
                            )
                            if prev_privileged_obs is not None and np.all(
                                    np.abs(privileged_obs - prev_privileged_obs) < 1e-4):
                                if success:
                                    print(f"✅ Episode seed_{seed}_ep_{ep_id} ({model_id[1]}) SUCCESS - Robot stuck during return-to-home")
                                    break
                                else:
                                    env.expert_phase = 0
                                    break
                            prev_privileged_obs = privileged_obs

                            rgb_images = env.capture_images_new(cameras=cameras)

                            if seed < num_vid:
                                for cam in cameras:
                                    video_writer[cam].append_data(rgb_images[f"{cam}-rgb"])

                            # Save images to episode directory
                            for cam in cameras:
                                imageio.imwrite(os.path.join(ep_path, f"env_{env_key}_cam_{cam}_step_{frame_id}.jpg"),
                                                rgb_images[f"{cam}-rgb"])
                        frame_id += 1

                        if step == steps_per_obj - 1:
                            env.expert_phase = 0

                except Exception as e:
                    print(f"❌ Exception in seed_{seed}_ep_{ep_id} ({model_id[1]}): {e}")
                    env.expert_phase = 0

                # Track success/failure and cleanup failed episodes
                if success:
                    success_list.append((ep_id, "s", frame_id - ep_frame_start))
                    print(f"💾 Keeping successful episode: {ep_path}")
                else:
                    success_list.append((ep_id, "f", frame_id - ep_frame_start))
                    # Remove failed episode directory
                    if os.path.exists(ep_path):
                        try:
                            import shutil
                            shutil.rmtree(ep_path)
                            print(f"🗑️  Removed failed episode: {ep_path}")
                        except Exception as e:
                            print(f"⚠️  Could not remove failed episode {ep_path}: {e}")

            # Save success info for this environment
            seed_path = os.path.join(save_dir, f"seed_{seed}")
            os.makedirs(seed_path, exist_ok=True)
            pickle.dump(success_list, open(os.path.join(seed_path, f"info_{env_key}.pkl"), "wb"))

            if idx == 0:
                cnt_list.append(frame_id)

            if seed < num_vid:
                for cam in cameras:
                    video_writer[cam].close()


    print(f"\n📊 Data Collection Summary:")
    print(f"   - Total frames collected: {np.sum(cnt_list)}")
    print(f"   - Only successful episodes were saved")
    print(f"   - Failed episodes were automatically deleted")
    print(f"   - Data saved in: {save_dir}")

    pickle.dump(cnt_list, open(os.path.join(save_dir, f"cnt.pkl"), "wb"))

def test_paired_collection():
    """Test function with minimal settings for verification."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    name = "along"

    if name == "along":
        from homebot_sapien.env.pick_and_place_panda_along import PickAndPlaceEnv
    elif name == "side":
        from homebot_sapien.env.pick_and_place_panda_side import PickAndPlaceEnv

    print(f"🧪 Testing paired data collection...")
    print(f"   - Environment: {name}")

    # Test environment creation
    try:
        rand_env = PickAndPlaceEnv(
            use_gui=False,
            device=device,
            obs_keys=(),
            domain_randomize=True,
            canonical=False
        )
        cano_env = PickAndPlaceEnv(
            use_gui=False,
            device=device,
            obs_keys=(),
            domain_randomize=True,
            canonical=True
        )
        print("✅ Both environments created successfully")

        # Test reset
        rand_env.reset(seed=0)
        cano_env.reset(seed=0)
        print("✅ Environment reset successful")

        # Test image capture
        rand_images = rand_env.capture_images_new(cameras=["third"])
        cano_images = cano_env.capture_images_new(cameras=["third"])
        print(f"✅ Image capture successful - rand: {list(rand_images.keys())}, cano: {list(cano_images.keys())}")

        return True

    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test_paired_collection()
    else:
        collect_rand_and_cano_data()
