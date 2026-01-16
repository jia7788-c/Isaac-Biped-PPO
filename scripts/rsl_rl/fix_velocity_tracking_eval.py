"""2.2 平地速度跟随评估脚本 / Velocity Tracking Evaluation Script for 2.2 Task"""

import argparse
import numpy as np
import time
import os
import json
from datetime import datetime
from typing import Optional, Tuple

from isaaclab.app import AppLauncher
import cli_args  # isort: skip

# 添加评估专用参数
parser = argparse.ArgumentParser(description="Evaluate 2.2 Flat Ground Velocity Tracking Task.")
parser.add_argument("--task", type=str, default="Isaac-Limx-PF-Blind-Flat-v0", help="Task name")
parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to trained model checkpoint")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments")
parser.add_argument("--mode", choices=["keyboard", "preset"], default="preset", 
                   help="Control mode: keyboard for interactive, preset for automated test")
parser.add_argument("--duration", type=int, default=60, help="Test duration in seconds (default: 60)")
parser.add_argument("--command_interval", type=float, default=2.0, 
                   help="Command update interval in seconds (preset mode only)")
parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible commands")
parser.add_argument("--output_dir", type=str, default="logs/velocity_tracking_eval", 
                   help="Output directory for evaluation results")
parser.add_argument("--video", action="store_true", default=False, help="Record evaluation video")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

from rsl_rl.runner import OnPolicyRunner
from isaaclab.envs import ManagerBasedRLEnvCfg, DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# Import extensions to set up environment tasks
import bipedal_locomotion  # noqa: F401


class KeyboardVelocityController:
    """键盘速度控制器 - 用于交互式测试"""
    def __init__(self, device='cuda:0'):
        self.device = device
        self.vx = 0.0  # 前进/后退速度 (m/s)
        self.vy = 0.0  # 左右平移速度 (m/s)
        self.omega = 0.0  # 旋转速度 (rad/s)
        
        # 控制参数
        self.speed_step = 0.1
        self.omega_step = 0.2
        self.max_vx = 1.0
        self.max_vy = 0.5
        self.max_omega = 1.0
        self.decay_rate = 0.95
        
        self.last_time = time.time()
        self.print_interval = 1.0  # 打印间隔
        
    def get_velocity_command(self) -> torch.Tensor:
        """获取当前速度命令"""
        try:
            import carb
            
            keyboard = carb.input.acquire_input_keyboard()
            events = keyboard.get_events()
            
            for event in events:
                if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                    # W/S: 前进/后退
                    if event.input == carb.input.KeyboardInput.W:
                        self.vx = min(self.vx + self.speed_step, self.max_vx)
                    elif event.input == carb.input.KeyboardInput.S:
                        self.vx = max(self.vx - self.speed_step, -self.max_vx)
                    
                    # A/D: 左移/右移
                    elif event.input == carb.input.KeyboardInput.A:
                        self.vy = min(self.vy + self.speed_step, self.max_vy)
                    elif event.input == carb.input.KeyboardInput.D:
                        self.vy = max(self.vy - self.speed_step, -self.max_vy)
                    
                    # Q/E: 左转/右转
                    elif event.input == carb.input.KeyboardInput.Q:
                        self.omega = min(self.omega + self.omega_step, self.max_omega)
                    elif event.input == carb.input.KeyboardInput.E:
                        self.omega = max(self.omega - self.omega_step, -self.max_omega)
                    
                    # R: 重置
                    elif event.input == carb.input.KeyboardInput.R:
                        self.vx = self.vy = self.omega = 0.0
                        print("[键盘] 速度已重置")
                    
                    # C: 显示当前速度
                    elif event.input == carb.input.KeyboardInput.C:
                        print(f"[键盘] 当前: vx={self.vx:.2f}, vy={self.vy:.2f}, omega={self.omega:.2f}")
        
        except Exception as e:
            # carb不可用时静默处理
            pass
        
        # 应用衰减
        self.vx *= self.decay_rate
        self.vy *= self.decay_rate
        self.omega *= self.decay_rate
        
        # 小量截断
        if abs(self.vx) < 0.01: self.vx = 0.0
        if abs(self.vy) < 0.01: self.vy = 0.0
        if abs(self.omega) < 0.01: self.omega = 0.0
        
        # 定期打印
        current_time = time.time()
        if current_time - self.last_time > self.print_interval:
            print(f"[键盘] 命令: vx={self.vx:.2f}, vy={self.vy:.2f}, omega={self.omega:.2f}")
            self.last_time = current_time
        
        return torch.tensor([[self.vx, self.vy, self.omega]], dtype=torch.float32, device=self.device)


class PresetVelocityGenerator:
    """固定速度循环生成器：60 秒内按顺序切换速度，每 2 s 切一次"""
    # 固定速度 (vx, vy, omega)
    FIXED_COMMANDS = [
        [ 0.0, 0.0, 0.3],
        [ 1.0,  0.0,  0.0],   # 前进
        [ 0.0, 0.5,  0.0],   # 左移
        [-0.8,  0.0,  0.0],   # 后退
        [ 0.0,  0.0, +0.3],   # 左转
        [ 0.0, -0.5,  0.0], 
        [ 0.8, 0.3, 0.0],
    ]

    def __init__(self, duration_seconds=60, update_interval=2.0, seed=None, device='cuda:0'):
        self.device            = device
        self.duration          = duration_seconds
        self.update_interval   = update_interval
        self.start_time        = None
        self.last_update_time  = None
        self.current_command   = None
        self.command_history   = []
        self.test_completed    = False
        self.cmd_idx           = 0          # 当前速度索引

        self.vx_range   = (-1.0, 1.5)   # 仅用于打印兼容
        self.vy_range   = (-0.5, 0.5)
        self.omega_range = (-0.5, 0.5)

    def get_velocity_command(self) -> Optional[torch.Tensor]:
        if self.start_time is None:
            self.start_time       = time.time()
            self.last_update_time = self.start_time

        elapsed = time.time() - self.start_time
        if elapsed > self.duration:
            if not self.test_completed:
                print("[固定速度] 60 秒测试完成")
                self.test_completed = True
            return None

        # 每 update_interval 秒切换下一条速度
        if (time.time() - self.last_update_time) > self.update_interval or self.current_command is None:
            vx, vy, omega = self.FIXED_COMMANDS[self.cmd_idx]
            self.current_command = torch.tensor([[vx, vy, omega]], dtype=torch.float32, device=self.device)
            self.last_update_time = time.time()

            self.command_history.append({
                'time': elapsed,
                'command': [vx, vy, omega],
                'step': len(self.command_history)
            })
            print(f"[固定速度] 新指令: vx={vx:.2f}, vy={vy:.2f}, omega={omega:.2f}")

            # 循环索引
            self.cmd_idx = (self.cmd_idx + 1) % len(self.FIXED_COMMANDS)

        return self.current_command

    def is_completed(self) -> bool:
        return self.test_completed

    def get_progress(self) -> float:
        if self.start_time is None:
            return 0.0
        return min((time.time() - self.start_time) / self.duration, 1.0)
    
class VelocityTrackingMetrics:
    """速度跟随性能指标记录器"""
    def __init__(self, num_envs=1):
        self.num_envs = num_envs
        # 数据记录
        self.command_history = []      # 指令速度 [vx, vy, omega]
        self.actual_velocity_history = []  # 实际速度
        self.orientation_history = []  # 基座姿态 [roll, pitch]
        
        # 统计信息
        self.total_steps = 0
        self.fall_count = 0
        self.start_time = None

        
    def start_recording(self):
        """开始记录"""
        self.start_time = time.time()
        
    def record_step(self, command, actual_velocity, base_orientation):
        """记录一步数据"""
        # 转换为numpy数组
        cmd_np = command.detach().cpu().numpy().flatten()
        vel_np = actual_velocity.detach().cpu().numpy().flatten()
        
        self.command_history.append(cmd_np)
        self.actual_velocity_history.append(vel_np)
        
        # 只记录roll和pitch
        if base_orientation is not None:
            ori_np = base_orientation.detach().cpu().numpy().flatten()
            if len(ori_np) >= 2:
                self.orientation_history.append(ori_np[:2])
            else:
                self.orientation_history.append(np.zeros(2))
        else:
            self.orientation_history.append(np.zeros(2))
        
        self.total_steps += 1
        
    def mark_terminated(self, terminated: torch.Tensor):
        """由主循环把 env.step 返回的 terminated 传进来"""
        # 统计当前步中，有多少个机器人发生了摔倒
        falls_this_step = torch.sum(terminated).item()
        self.fall_count += falls_this_step

    
    def calculate_metrics(self) -> dict:
        """计算2.2任务的三个评分标准"""
        if self.total_steps == 0:
            return self._empty_metrics()
        
        # 确保数据长度一致
        min_len = min(len(self.command_history), len(self.actual_velocity_history))
        cmd_array = np.array(self.command_history[:min_len])
        vel_array = np.array(self.actual_velocity_history[:min_len])
        
        # 1. 速度追踪均方误差 (MSE)
        velocity_errors = cmd_array - vel_array
        velocity_mse = float(np.mean(velocity_errors ** 2))
        
        # 各分量误差
        if velocity_errors.shape[1] >= 3:
            vx_mse = float(np.mean(velocity_errors[:, 0] ** 2))
            vy_mse = float(np.mean(velocity_errors[:, 1] ** 2))
            omega_mse = float(np.mean(velocity_errors[:, 2] ** 2))
        else:
            vx_mse = vy_mse = omega_mse = 0.0
        
        # 2. 姿态稳定性 (Roll/Pitch震荡幅度)
        if len(self.orientation_history) > 0:
            orientation_array = np.array(self.orientation_history[:min_len])
            if orientation_array.shape[1] >= 2:
                roll_std = float(np.std(orientation_array[:, 0]))
                pitch_std = float(np.std(orientation_array[:, 1]))
            else:
                roll_std = pitch_std = 0.0
        else:
            roll_std = pitch_std = 0.0

        avg_fall_count = self.fall_count / self.num_envs
        # 3. 存活率
        survival_rate = 1.0 - (avg_fall_count / max(self.total_steps, 1))
        
        # 其他统计
        elapsed_time = time.time() - self.start_time if self.start_time else 0
        steps_per_second = self.total_steps / elapsed_time if elapsed_time > 0 else 0
        
        return {
            # 速度追踪
            'velocity_mse': velocity_mse,
            'velocity_rmse': float(np.sqrt(velocity_mse)),
            'vx_mse': vx_mse,
            'vy_mse': vy_mse,
            'omega_mse': omega_mse,
            'vx_rmse': float(np.sqrt(vx_mse)),
            'vy_rmse': float(np.sqrt(vy_mse)),
            'omega_rmse': float(np.sqrt(omega_mse)),
            
            # 姿态稳定性
            'roll_std': roll_std,
            'pitch_std': pitch_std,
            
            # 存活率
            'survival_rate': survival_rate,
            'total_steps': self.total_steps,
            'fall_count': avg_fall_count,
            
            # 效率
            'total_time': elapsed_time,
            'steps_per_second': steps_per_second,
            'num_samples': min_len
        }
    
    def _empty_metrics(self) -> dict:
        """空数据时的默认指标"""
        return {
            'velocity_mse': 0.0, 'velocity_rmse': 0.0,
            'vx_mse': 0.0, 'vy_mse': 0.0, 'omega_mse': 0.0,
            'vx_rmse': 0.0, 'vy_rmse': 0.0, 'omega_rmse': 0.0,
            'roll_std': 0.0, 'pitch_std': 0.0,
            'survival_rate': 0.0, 'total_steps': 0, 'fall_count': 0,
            'total_time': 0.0, 'steps_per_second': 0.0, 'num_samples': 0
        }
    
    def print_summary(self):
        """打印评估摘要"""
        metrics = self.calculate_metrics()
        
        print("\n" + "="*70)
        print("2.2 平地速度跟随 - 评估结果")
        print("="*70)
        
        if self.total_steps == 0:
            print("❌ 无有效数据记录")
            return
        
        print(f"测试时长: {metrics['total_time']:.1f}秒")
        print(f"总步数: {metrics['total_steps']}")
        print(f"有效样本: {metrics['num_samples']}")
        
        print("\n" + "-"*70)
        print("1. 速度追踪误差 (MSE):")
        print(f"   • 总体MSE: {metrics['velocity_mse']:.6f}")
        print(f"   • 总体RMSE: {metrics['velocity_rmse']:.6f} m/s")
        print(f"   • vx追踪: MSE={metrics['vx_mse']:.6f}, RMSE={metrics['vx_rmse']:.6f} m/s")
        print(f"   • vy追踪: MSE={metrics['vy_mse']:.6f}, RMSE={metrics['vy_rmse']:.6f} m/s")
        print(f"   • omega追踪: MSE={metrics['omega_mse']:.6f}, RMSE={metrics['omega_rmse']:.6f} rad/s")
        
        print("\n2. 姿态稳定性:")
        print(f"   • Roll标准差: {metrics['roll_std']:.6f} rad")
        print(f"   • Pitch标准差: {metrics['pitch_std']:.6f} rad")
        
        print("\n3. 存活率:")
        print(f"   • 存活率: {metrics['survival_rate']:.2%}")
        print(f"   • 平均摔倒次数: {metrics['fall_count']:.2f}")
        
        print("\n" + "-"*70)
        print("性能评级:")
        
        # 根据2.2任务评分标准评级
        velocity_grade = "优秀" if metrics['velocity_mse'] < 0.05 else "良好" if metrics['velocity_mse'] < 0.1 else "需要改进"
        posture_grade = "优秀" if metrics['roll_std'] < 0.1 and metrics['pitch_std'] < 0.1 else "良好" if metrics['roll_std'] < 0.2 and metrics['pitch_std'] < 0.2 else "需要改进"
        survival_grade = "优秀" if metrics['survival_rate'] > 0.95 else "良好" if metrics['survival_rate'] > 0.8 else "需要改进"
        
        print(f"   • 速度追踪: {velocity_grade}")
        print(f"   • 姿态稳定: {posture_grade}")
        print(f"   • 存活能力: {survival_grade}")
        
        print("="*70)
    
    def save_results(self, output_dir: str, command_generator=None):
        """保存评估结果"""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        metrics = self.calculate_metrics()
        
        # 保存指标为JSON
        results_file = os.path.join(output_dir, f"velocity_tracking_results_{timestamp}.json")
        results_data = {
            'timestamp': timestamp,
            'metrics': metrics,
            'test_config': {
                'mode': args_cli.mode,
                'duration': args_cli.duration,
                'command_interval': args_cli.command_interval,
                'seed': args_cli.seed
            }
        }
        
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2, default=float)
        
        print(f"[保存] 评估结果已保存至: {results_file}")
        return results_file


def modify_environment_commands(env, velocity_command: torch.Tensor) -> torch.Tensor:
    """修改环境中的速度命令"""
    # 对于大多数Isaac Lab环境，命令通过observations传递
    # 这里我们返回修改后的命令张量，将在主循环中使用
    return velocity_command


def extract_observation_data(infos: dict) -> dict:
    """从环境信息中提取观测数据"""
    data = {}
    
    # 寻找速度数据
    for key in infos:
        if key != "observations":
            key_lower = key.lower()
            if any(term in key_lower for term in ['vel', 'velocity']):
                data['velocity'] = infos[key]
            elif any(term in key_lower for term in ['ori', 'orientation', 'rot']):
                data['orientation'] = infos[key]
    
    # 如果没找到，尝试从observations中找
    if "observations" in infos:
        obs_dict = infos["observations"]
        for key in obs_dict:
            key_lower = key.lower()
            if any(term in key_lower for term in ['vel', 'velocity']):
                data['velocity'] = obs_dict[key]
            elif any(term in key_lower for term in ['ori', 'orientation']):
                data['orientation'] = obs_dict[key]
    
    return data


def main():
    """主评估函数"""
    print("="*70)
    print("2.2 平地速度跟随任务评估")
    print("="*70)
    
    # 解析环境配置
    env_cfg: ManagerBasedRLEnvCfg = parse_env_cfg(
        task_name=args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs
    )
    if hasattr(env_cfg, "episode_length_s"):
        env_cfg.episode_length_s = 100.0  # 增加秒数
    if hasattr(env_cfg, "max_episode_length"):
        env_cfg.max_episode_length = 10000 # 增加步数


    # 指定日志目录
    if args_cli.checkpoint_path is None:
        log_root_path = os.path.join("logs", "rsl_rl", "velocity_tracking_eval")
        log_root_path = os.path.abspath(log_root_path)
        resume_path = get_checkpoint_path(log_root_path, "latest", "latest")
    else:
        resume_path = args_cli.checkpoint_path
    log_dir = os.path.dirname(resume_path)
    
    # 创建环境
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "velocity_tracking"),
            "step_trigger": lambda step: step % 100 == 0,
            "video_length": 200,
            "disable_logger": True,
        }
        print("[INFO] Recording evaluation video.")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    
    # 如果是多智能体环境，转换为单智能体
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    
    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)
    
    # 加载模型
    print(f"[加载] 从检查点加载模型: {resume_path}")
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)
    
    # 获取推理策略
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)
    encoder = ppo_runner.get_inference_encoder(device=env.unwrapped.device)
    
    # 初始化控制器
    if args_cli.mode == "keyboard":
        controller = KeyboardVelocityController()
        print("\n[模式] 键盘控制")
        print("控制说明:")
        print("  W/S - 前进/后退 (vx)")
        print("  A/D - 左移/右移 (vy)")
        print("  Q/E - 左转/右转 (omega)")
        print("  R - 重置速度")
        print("  C - 显示当前速度")
        print("⚠️ 请点击Isaac Sim的3D视图窗口使其获得焦点！")
    else:
        controller = PresetVelocityGenerator(
            duration_seconds=args_cli.duration,
            update_interval=args_cli.command_interval,
        )
        print(f"\n[模式] 预设脚本 ({args_cli.duration}秒测试)")
        print(f"指令间隔: {args_cli.command_interval}秒")
        print(f"速度范围: vx=[{controller.vx_range[0]:.1f}, {controller.vx_range[1]:.1f}] m/s")
        print(f"         vy=[{controller.vy_range[0]:.1f}, {controller.vy_range[1]:.1f}] m/s")
        print(f"         omega=[{controller.omega_range[0]:.1f}, {controller.omega_range[1]:.1f}] rad/s")
    
    # 初始化性能记录器
    metrics = VelocityTrackingMetrics(num_envs=args_cli.num_envs)
    metrics.start_recording()
    
    # 重置环境
    obs, obs_dict = env.get_observations()
    obs_history = obs_dict["observations"].get("obsHistory")
    if obs_history is not None:
        obs_history = obs_history.flatten(start_dim=1)
    commands = obs_dict["observations"].get("commands")
    
    num_envs = commands.shape[0] if commands is not None else 1
    print(f"[环境] 数量: {num_envs}")
    print("[开始] 评估开始...")
    
    # 主评估循环
    step_count = 0
    last_print_time = time.time()
    last_progress_print = 0
    
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                # 获取速度命令
                if args_cli.mode == "preset" and hasattr(controller, 'is_completed') and controller.is_completed():
                    print("[完成] 预设测试完成")
                    break
                
                velocity_command = controller.get_velocity_command()
                if velocity_command is None:
                    # 对于键盘模式，None表示无输入，使用零命令
                    if args_cli.mode == "keyboard":
                        velocity_command = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, device=env.unwrapped.device)
                    else:
                        break
                
                # 修改环境命令
                modified_commands = modify_environment_commands(env, velocity_command)
                if modified_commands is not None:
                    commands = modified_commands.repeat(num_envs, 1)
                
                # 策略推理
                if obs_history is not None:
                    est = encoder(obs_history)
                    policy_input = torch.cat((est, obs, commands), dim=-1)
                    # 额外检查设备一致性
                    if policy_input.device != env.unwrapped.device:
                        policy_input = policy_input.to(env.unwrapped.device)
                    actions = policy(policy_input.detach())
                else:
                    policy_input = torch.cat((obs, commands), dim=-1)
                    # 额外检查设备一致性
                    if policy_input.device != env.unwrapped.device:
                        policy_input = policy_input.to(env.unwrapped.device)
                    actions = policy(policy_input.detach())
                
                # 环境步进
                obs, _, terminated, infos = env.step(actions)
                # 单环境
                metrics.mark_terminated(terminated)
                # 多环境并行就 metrics.mark_terminated(bool(terminated.any()))
                if obs_history is not None:
                    obs_history = infos["observations"].get("obsHistory")
                    if obs_history is not None:
                        obs_history = obs_history.flatten(start_dim=1)
                
                # 直接从观测字典中提取数据  
                obs_dict = infos.get("observations", {})  
                actual_velocity = None  
                base_orientation = None  
                
                if "critic" in obs_dict:  
                    critic_obs = obs_dict["critic"]  
                    if critic_obs.shape[1] >= 3:  
                        actual_velocity = critic_obs[:, :3]  # [vx, vy, omega]  
                
                if "policy" in obs_dict:  
                    policy_obs = obs_dict["policy"]  
                    if policy_obs.shape[1] >= 3:  
                        base_orientation = policy_obs[:, :3]  # [wx, wy, wz]  
                
                # 记录性能数据  
                if actual_velocity is not None and base_orientation is not None:  
                    metrics.record_step(  
                        velocity_command,  
                        actual_velocity.mean(dim=0),  
                        base_orientation.mean(dim=0)  
                    )
                
                step_count += 1
                
                # 定期打印进度
                current_time = time.time()
                if current_time - last_print_time > 2.0:  # 每2秒打印一次
                    fps = step_count / (current_time - last_print_time) if step_count > 0 else 0
                    
                    if args_cli.mode == "preset":
                        progress = controller.get_progress() * 100
                        if int(progress) >= last_progress_print + 10:
                            print(f"[进度] {progress:.0f}% - 步数: {step_count}, FPS: {fps:.1f}")
                            last_progress_print = int(progress)
                    else:
                        # 键盘模式显示当前命令
                        cmd = velocity_command[0]
                        print(f"[状态] 步数: {step_count}, 命令: vx={cmd[0].item():.2f}, "
                              f"vy={cmd[1].item():.2f}, omega={cmd[2].item():.2f}, FPS: {fps:.1f}")
                    
                    last_print_time = current_time
                
                # 检查手动中断条件（例如持续运行时间）
                if args_cli.mode == "keyboard" and metrics.total_steps > 0:
                    elapsed = current_time - metrics.start_time
                    if elapsed > args_cli.duration and args_cli.duration > 0:
                        print(f"[完成] 达到设定时长 {args_cli.duration}秒")
                        break
    
    except KeyboardInterrupt:
        print("\n[中断] 用户中断评估")
    except Exception as e:
        print(f"[错误] 评估过程中出现异常: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 输出评估结果
        print("\n" + "="*70)
        print("评估完成")
        print("="*70)
        
        metrics.print_summary()
        
        # 保存结果
        if args_cli.output_dir:
            output_path = metrics.save_results(args_cli.output_dir, 
                                             controller if args_cli.mode == "preset" else None)
            print(f"[保存] 结果文件: {output_path}")
        
        # 关闭环境
        env.close()
        print("[完成] 环境已关闭")


if __name__ == "__main__":
    # 运行评估
    main()
    
    # 关闭仿真应用
    simulation_app.close()