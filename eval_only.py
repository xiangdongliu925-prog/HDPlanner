# eval_only.py
import os
import numpy as np
import torch

from model import PolicyNet
from worker import Worker
from parameter import *

def load_policy_from_checkpoint(policy: PolicyNet, ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "policy_model" in ckpt:
        policy.load_state_dict(ckpt["policy_model"])
    else:
        # 兼容有人保存了纯 state_dict 的情况
        policy.load_state_dict(ckpt)
    policy.to(device)
    policy.eval()
    return ckpt

def main():
    device = torch.device("cuda") if USE_GPU else torch.device("cpu")

    # 这里优先用 parameter.py 的 model_path，如果你想直接指定路径，就改成硬编码
    ckpt_path = os.path.join(model_path, "checkpoint.pth")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"提示：检查 parameter.py 的 FOLDER_NAME / model_path 是否和你的 checkpoint 目录一致。"
        )

    policy = PolicyNet(LOCAL_NODE_INPUT_DIM, EMBEDDING_DIM)
    ckpt = load_policy_from_checkpoint(policy, ckpt_path, device)

    # 跑多少局
    episodes = 20
    save_gif_every = 10  # 每局都保存 gif；不想保存就设成 0

    metrics = {"travel_dist": [], "explored_rate": [], "success_rate": []}

    for ep in range(1, episodes + 1):
        save_img = (save_gif_every > 0 and ep % save_gif_every == 0)
        w = Worker(meta_agent_id=0, policy_net=policy, global_step=ep, device=device, save_image=save_img)
        w.run_episode()

        for k in metrics:
            metrics[k].append(w.perf_metrics[k])

        print(f"[{ep:03d}/{episodes}] "
              f"success={w.perf_metrics['success_rate']} "
              f"explored={w.perf_metrics['explored_rate']:.3f} "
              f"travel={w.perf_metrics['travel_dist']:.2f}")

    print("\n=== Averages ===")
    print("success_rate:", np.mean(metrics["success_rate"]))
    print("explored_rate:", np.mean(metrics["explored_rate"]))
    print("travel_dist:", np.mean(metrics["travel_dist"]))

    if isinstance(ckpt, dict) and "episode" in ckpt:
        print("Loaded checkpoint episode:", ckpt["episode"])

if __name__ == "__main__":
    main()
