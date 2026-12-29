1. 需要安装Ubuntu还有支持cuda的英伟达显卡以及支持EGL渲染的环境。安装WSL2和Ubuntu
2. 然后 `wsl.exe -d Ubuntu` 启动
3. 随后运行

   ```bash
   nvidia-smi
   sudo apt update
   sudo apt install -y libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglib2.0-0 libglfw3
   conda create -n smolvla python=3.12 pip -y
   conda activate smolvla
   python -m pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available())"
   ```

最后一行如果是**True**那么证明cuda可用可以继续

## 运行脚本

1. `python scripts/run_smolvla_one.py` 运行一个episode-libero task1，并且保存视频到`videos/smolvla_one.mp4`

2. `python scripts/verify_params.py` 运行三种参数对比不同的action_steps和num_steps顺序分别测试 (10, 10)、(5, 10)、(10, 2)。输出包含实际执行的前五步动作、模型调用次数和每次调用平均执行步数。最后一个动作块按实际步数计入

> **tips:** 默认缓存为 `~/.cache/huggingface/hub`，支持 HF_HOME 和 HF_HUB_CACHE。LIBERO 使用默认配置 `~/.libero/config.yaml` 和资源目录 `~/.cache/libero/assets`。首次运行如提示设置数据集路径，按默认选项继续
