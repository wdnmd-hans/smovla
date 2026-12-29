"""One LIBERO Object episode with the pretrained SmolVLA policy."""

import os
from pathlib import Path
from statistics import mean
from time import perf_counter

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env_pre_post_processors, make_task_env
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_eval import rollout


class TimedSmolVLA(SmolVLAPolicy):
    """Time only new action chunks, excluding steps served from LeRobot's queue."""

    def _get_action_chunk(self, *args, **kwargs):
        torch.cuda.synchronize()
        start = perf_counter()
        actions = super()._get_action_chunk(*args, **kwargs)
        torch.cuda.synchronize()
        self.latencies_ms.append((perf_counter() - start) * 1000)
        return actions


TASK_ID = 1


def cached_snapshot(repo, revision, files):
    """Resolve each required file locally first, including partially cached snapshots."""
    for filename in files:
        path = try_to_load_from_cache(repo, filename, revision=revision)
        if not isinstance(path, str):
            path = hf_hub_download(repo, filename, revision=revision)
    return str(Path(path).parent)


def load_policy(n_action_steps=None, num_steps=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SmolVLA inference")
    checkpoint = cached_snapshot(
        "lerobot/smolvla_libero",
        "1611e7bf8e0769ca05e39c7604fdee32a96dd82d",
        [
            "config.json", "model.safetensors", "policy_preprocessor.json",
            "policy_postprocessor.json",
            "policy_preprocessor_step_5_normalizer_processor.safetensors",
            "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        ],
    )
    config = SmolVLAConfig.from_pretrained(checkpoint)
    vlm = cached_snapshot(
        config.vlm_model_name,
        "4cde9d208e19519c36917aa170fffc7e381aa0ad",
        [
            "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
            "processor_config.json", "preprocessor_config.json", "chat_template.json",
        ],
    )
    config.device = "cuda"
    config.vlm_model_name = vlm
    config.load_vlm_weights = False  # The policy checkpoint contains all VLM parameters.
    if n_action_steps is not None:
        config.n_action_steps = n_action_steps
    if num_steps is not None:
        config.num_steps = num_steps
    policy = TimedSmolVLA.from_pretrained(checkpoint, config=config, strict=True)
    policy.eval().requires_grad_(False)
    policy.latencies_ms = []
    pre, post = make_pre_post_processors(
        config, pretrained_path=checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "tokenizer_processor": {"tokenizer_name": vlm},
        },
    )
    return policy, pre, post


def select_egl_device():
    if os.environ.get("MUJOCO_GL") != "egl" or "MUJOCO_EGL_DEVICE_ID" in os.environ:
        return
    from mujoco.egl import egl_ext as egl
    from OpenGL.error import EGLError

    for index, device in enumerate(egl.eglQueryDevicesEXT()):
        display = egl.eglGetPlatformDisplayEXT(egl.EGL_PLATFORM_DEVICE_EXT, device, None)
        try:
            if egl.eglInitialize(display, None, None):
                os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
                return
        except EGLError:
            continue
    raise RuntimeError("No usable EGL device found")


@torch.inference_mode()
def main():
    select_egl_device()
    torch.manual_seed(0)
    policy, pre, post = load_policy()
    config = policy.config
    env_config = LiberoEnvConfig(task="libero_object", task_ids=[TASK_ID])
    env_pre, env_post = make_env_pre_post_processors(env_config, config)
    output = Path(__file__).resolve().parents[1] / "videos" / "smolvla_one.mp4"
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".partial.mp4")
    env = make_task_env(env_config, task_id=TASK_ID, n_envs=1)
    try:
        with imageio.get_writer(temporary, fps=env_config.fps, codec="libx264",
                                macro_block_size=2) as video:
            torch.cuda.reset_peak_memory_stats()
            result = rollout(
                env, policy, env_pre, env_post, pre, post, seeds=[0],
                render_callback=lambda batch: video.append_data(batch.call("render")[0]),
            )
            peak_mb = torch.cuda.max_memory_allocated() / 1_000_000
        if not result["done"][0, -1].item():
            raise RuntimeError("Incomplete episode")
        temporary.replace(output)
    finally:
        env.close()
        temporary.unlink(missing_ok=True)

    print(f"task=libero_object task_id={TASK_ID} n_action_steps={config.n_action_steps}")
    print(f"success={bool(result['success'][0].any().item())}")
    print(f"mean_inference_ms={mean(policy.latencies_ms):.2f}")
    print(f"peak_gpu_memory_MB={peak_mb:.2f}")
    print(f"episode_steps={result['done'].shape[1]}")
    print(f"video={output}")


if __name__ == "__main__":
    main()
