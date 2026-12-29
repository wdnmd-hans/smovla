"""Compare SmolVLA settings from the same LIBERO initial state."""

from statistics import mean

from run_smolvla_one import TASK_ID, load_policy, select_egl_device
import torch
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env_pre_post_processors, make_task_env
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.constants import ACTION
from lerobot.utils.random_utils import set_seed


@torch.inference_mode()
def run(n_action_steps, num_steps):
    set_seed(0)
    policy, pre, post = load_policy(n_action_steps, num_steps)
    config = policy.config
    env_config = LiberoEnvConfig(task="libero_object", task_ids=[TASK_ID])
    env_pre, env_post = make_env_pre_post_processors(env_config, config)
    env = make_task_env(env_config, task_id=TASK_ID, n_envs=1)
    try:
        set_seed(0)
        result = rollout(env, policy, env_pre, env_post, pre, post, seeds=[0])
    finally:
        env.close()

    actions = result[ACTION][0]
    calls = len(policy.latencies_ms)
    if not result["done"][0, -1].item() or not calls:
        raise RuntimeError("Incomplete rollout")
    metrics = {
        "episode_steps": str(len(actions)),
        "num_model_calls": str(calls),
        "avg_exec_steps": f"{len(actions) / calls:.3f}",
        "success": str(result["success"][0].any().item()),
        "mean_inference_ms": f"{mean(policy.latencies_ms):.2f}",
    }
    for index, action in enumerate(actions[:5], 1):
        metrics[f"action_{index}"] = " ".join(f"{v:+.6f}" for v in action.tolist())
    return metrics


def main():
    select_egl_device()
    settings = [(10, 10), (5, 10), (10, 2)]
    results = [run(*pair) for pair in settings]
    print("libero_object task_id=1 seed=0")
    print(f"{'metric':20}" + " | ".join(f'n_action_steps={n}, num_steps={s}'.ljust(69)
                                         for n, s in settings))
    for key in results[0]:
        print(f"{key:20}" + " | ".join(row[key].ljust(69) for row in results))


if __name__ == "__main__":
    main()

