# 双足机器人强化学习项目 / Bipedal Robot RL Locomotion Learning Project

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/20.04/)
[![Windows platform](https://img.shields.io/badge/platform-windows--64-orange.svg)](https://www.microsoft.com/en-us/)


## 概述 / Overview

该仓库用于训练和仿真双足机器人，例如[limxdynamics TRON1](https://www.limxdynamics.com/en/tron1)。
借助[Isaac Lab](https://github.com/isaac-sim/IsaacLab)框架，训练双足机器人在不同环境中行走，包括平地、粗糙地形、楼梯以及混合地形。

This repository is used to train and simulate bipedal robots, such as [limxdynamics TRON1](https://www.limxdynamics.com/en/tron1).
With the help of [Isaac Lab](https://github.com/isaac-sim/IsaacLab), we can train the bipedal robots to walk in different environments, such as flat, rough, and stairs.

**关键词 / Keywords:** isaaclab, locomotion, bipedal, pointfoot, TRON1

## 安装 / Installation

```bash
git clone https://github.com/jia7788-c/Isaac-Biped-PPO.git
```

```bash
# Enter the repository
conda activate env_name
cd Isaac-Biped-PPO/walk
```

- Using a python interpreter that has Isaac Lab installed, install the library

```bash
python -m pip install -e exts/bipedal_locomotion
```

- 为了使用MLP分支，需要安装该库 / To use the mlp branch, install the library

```bash
cd Isaac-Biped-PPO/walk/rsl_rl
python -m pip install -e .
```

## IDE设置（可选）/ Set up IDE (Optional)

要设置IDE，请按照以下说明操作：
To setup the IDE, please follow these instructions:

- 将.vscode/settings.json中的路径替换成使用者所使用的Isaaclab和python路径，这样当使用者对Isaaclab官方函数或变量进行检索的时候，可以直接跳入配置环境代码的定义。

- Replace the path in .vscode/settings.json with the Isaaclab and python paths used by the user. This way, when the user retrieves the official functions or variables of Isaaclab, they can directly jump into the definition of the configuration environment code.

## 训练双足机器人智能体 / Training the bipedal robot agent

- 使用`scripts/rsl_rl/train.py`脚本直接训练机器人，指定任务：
  Use the `scripts/rsl_rl/train.py` script to train the robot directly, specifying the task:
- 训练平地行走的机器人：Training robots to walk on flat ground:
```bash
python3 scripts/rsl_rl/train.py --task=Isaac-Limx-PF-Blind-Flat-v0 --headless
```
- 训练混合地形行走的机器人：Training robots to walk on mixed terrain:
```bash
python3 scripts/rsl_rl/train.py --task=Isaac-Limx-PF-Blind-Rough-Mixed-v0 --headless 
```

- 以下参数可用于自定义训练：
  The following arguments can be used to customize the training:
    * --headless: 以无渲染模式运行仿真 / Run the simulation in headless mode
    * --num_envs: 要运行的并行环境数量 / Number of parallel environments to run
    * --max_iterations: 最大训练迭代次数 / Maximum number of training iterations
    * --save_interval: 保存模型的间隔 / Interval to save the model
    * --seed: 随机数生成器的种子 / Seed for the random number generator

## 运行训练好的模型 / Playing the trained model

- 要运行训练好的模型：
  To play a trained model:

```bash
python3 scripts/rsl_rl/play.py --task=Isaac-Limx-PF-Blind-Flat-Play-v0 --checkpoint_path=path/to/checkpoint
```

- 以下参数可用于自定义运行：
  The following arguments can be used to customize the playing:
    * --num_envs: 要运行的并行环境数量 / Number of parallel environments to run
    * --headless: 以无头模式运行仿真 / Run the simulation in headless mode
    * --checkpoint_path: 要加载的检查点路径 / Path to the checkpoint to load


## 模型平地速度跟随测试 / Model Ground Speed Tracking Test
- 要测试训练好的模型速度误差：

```bash
python3 scripts/rsl_rl/velocity_tracking_eval.py --task=Isaac-Limx-PF-Blind-Flat-v0 --checkpoint_path=path/to/checkpoint --mode preset --duration 60 --command_interval 2.0
```
- 以下参数可用于自定义运行：
  The following arguments can be used to customize the playing:
    * --num_envs: 要运行的并行环境数量 / Number of parallel environments to run
    * --checkpoint_path: 要加载的检查点路径 / Path to the checkpoint to load
    * --headless: 以无头模式运行仿真 / Run the simulation in headless mode
    * --mode: 速度指令来源（preset: 固定速度指令，keyboard: 键盘交互测试） / Speed Command Source (preset: Fixed speed command, keyboard: Keyboard interaction test)
    * --duration: 测试总时长 / Total test duration
    * --command_interval: preset模式下速度切换指令间隔（秒） / Interval between speed switching commands in preset mode (seconds)



## 模型抗干扰鲁棒性测试 / Model Robustness Testing Against Interference

- 要测试训练好的模型抗干扰鲁棒性：
```bash
python3 scripts/rsl_rl/disturbance_rejection_eval.py --task=Isaac-Limx-PF-Blind-Flat-v0 --checkpoint_path=path/to/checkpoint --min_impulse 100 --max_impulse 1000 --output_dir logs/evaluation_2_3 --direction random --force_duration 0.1
```
- 以下参数可用于自定义运行：
  The following arguments can be used to customize the playing:
    * --num_envs: 要运行的并行环境数量 / Number of parallel environments to run
    * --checkpoint_path: 要加载的检查点路径 / Path to the checkpoint to load
    * --min_impulse: 测试的最小外力冲量 / Minimum external force impulse for testing
    * --max_impulse: 测试的最大外力冲量 / Maximum external force impulse during testing
    * --num_tests: 随机扰动测试次数 / Number of random disturbance tests
    * --direction: 扰动施加方向 / Disturbance application direction
    * --force_duration: 外力施加持续时间 / Duration of external force application


**学习框架概述 / Overview of the learning framework.**

- 策略使用PPO在异步actor-critic框架内进行训练，动作由历史观察信息编码器和本体感受确定。**灵感来自论文CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion. ([H. Wang, H. Luo, W. Zhang, and H. Chen (2024)](https://doi.org/10.1109/LRA.2024.3457379))**

  The policies are trained using PPO within an asymmetric actor-critic framework, with actions determined by history observations latent and proprioceptive observation. **Inspired by the paper CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion. ([H. Wang, H. Luo, W. Zhang, and H. Chen (2024)](https://doi.org/10.1109/LRA.2024.3457379))**



## 视频演示 / Video Demonstration

### Isaac Lab中的仿真 / Simulation in Isaac Lab
- **点足盲目平地+速度测试+抗干扰测试+混合地形 / Pointfoot blind flat ground + speed test + anti-interference test + mixed terrain**: 
[limxtron1-win\result.mp4](https://youtu.be/bh8gCyY9KLM)



## 致谢 / Acknowledgements

本项目使用以下开源库：
This project uses the following open-source libraries:
- [IsaacLabExtensionTemplate](https://github.com/isaac-sim/IsaacLabExtensionTemplate)
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl/tree/master)
- [bipedal_locomotion_isaaclab](https://github.com/Andy-xiong6/bipedal_locomotion_isaaclab)
- [tron1-rl-isaaclab](https://github.com/limxdynamics/tron1-rl-isaaclab)

**贡献者 / Contributors:**
- Yujia Zhang
- Xiaoya Shi

