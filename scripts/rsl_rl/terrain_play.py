"""RSL-RL智能体地形遍历测试脚本 - 支持目标点导航 / Script to test terrain traversal with target navigation."""

"""首先启动Isaac Sim仿真器 / Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# 添加argparse参数 / Add argparse arguments
parser = argparse.ArgumentParser(description="Test terrain traversal with RL agent.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during testing.")
parser.add_argument("--video_length", type=int, default=3000, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--checkpoint_path", type=str, default=None, help="Relative path to checkpoint file.")
parser.add_argument("--max_steps", type=int, default=3000, help="Maximum steps for traversal test.")
parser.add_argument("--target_distance", type=float, default=10.0, help="Target distance to reach (meters).")
parser.add_argument("--save_metrics", action="store_true", default=False, help="Save metrics to file.")
parser.add_argument("--target_x", type=float, default=None, help="Target X position (if None, use target_distance in +X direction).")
parser.add_argument("--target_y", type=float, default=None, help="Target Y position (if None, use 0).")
parser.add_argument("--navigation_mode", type=str, default="command", choices=["command", "direct", "hybrid"],
                    help="Navigation mode: 'command' (modify command input), 'direct' (override actions), 'hybrid' (both)")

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
import os
import torch
import numpy as np
import json
from datetime import datetime

from rsl_rl.runner import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg, DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
# Import extensions to set up environment tasks
import bipedal_locomotion  # noqa: F401
from bipedal_locomotion.utils.wrappers.rsl_rl import RslRlPpoAlgorithmMlpCfg, export_mlp_as_onnx, export_policy_as_jit


class NavigationController:
    """导航控制器 - 引导机器人从A点到B点 / Navigation controller to guide robot from A to B"""
    
    def __init__(self, num_envs, device, navigation_mode="command"):
        self.num_envs = num_envs
        self.device = device
        self.navigation_mode = navigation_mode
        self.target_positions = None
        self.start_positions = None
        
    def set_target(self, target_pos):
        """设置目标位置 / Set target position
        
        Args:
            target_pos: (num_envs, 2) or (2,) for [x, y] target position
        """
        # 确保张量在正确的设备上 / Ensure tensor is on correct device
        if not isinstance(target_pos, torch.Tensor):
            target_pos = torch.tensor(target_pos, device=self.device, dtype=torch.float32)
        else:
            target_pos = target_pos.to(self.device)
            
        if target_pos.dim() == 1:
            target_pos = target_pos.unsqueeze(0).repeat(self.num_envs, 1)
        self.target_positions = target_pos
        
    def set_start(self, start_pos):
        """设置起始位置 / Set start position"""
        self.start_positions = start_pos[:, :2].clone()
        
    def compute_navigation_command(self, current_pos, current_heading=None):
        """计算导航命令 / Compute navigation command
        
        Args:
            current_pos: (num_envs, 3) current robot position
            current_heading: (num_envs, 4) current robot orientation (quaternion)
            
        Returns:
            nav_command: (num_envs, 3) [vx, vy, omega_z] velocity commands
        """
        if self.target_positions is None:
            return torch.zeros(self.num_envs, 3, device=self.device)
        
        # 确保 current_pos 在正确的设备上 / Ensure current_pos is on correct device
        current_pos = current_pos.to(self.device)
        if current_heading is not None:
            current_heading = current_heading.to(self.device)
        
        # 计算到目标的向量 / Calculate vector to target
        current_pos_2d = current_pos[:, :2]
        to_target = self.target_positions - current_pos_2d
        distance_to_target = torch.norm(to_target, dim=1, keepdim=True)
        
        # 归一化方向 / Normalize direction
        direction = to_target / (distance_to_target + 1e-6)
        
        # 如果有朝向信息，计算相对角度 / If heading available, compute relative angle
        if current_heading is not None:
            # 从四元数提取yaw角 / Extract yaw from quaternion
            yaw = self._quat_to_yaw(current_heading)
            
            # 计算目标角度 / Calculate target angle
            target_yaw = torch.atan2(to_target[:, 1], to_target[:, 0])
            
            # 角度差 / Angle difference
            angle_diff = self._normalize_angle(target_yaw - yaw)
            
            # 角速度命令（比例控制）/ Angular velocity command (proportional control)
            omega_z = torch.clamp(2.0 * angle_diff, -1.0, 1.0).unsqueeze(1)
        else:
            omega_z = torch.zeros(self.num_envs, 1, device=self.device)
        
        # 线速度命令（距离越远速度越快，但有上限）/ Linear velocity (faster when far, but capped)
        desired_speed = torch.clamp(distance_to_target, 0.0, 1.0)
        
        # 在机器人坐标系下的速度命令 / Velocity in robot frame
        if current_heading is not None:
            yaw = self._quat_to_yaw(current_heading)
            # 转换到机器人坐标系 / Transform to robot frame
            cos_yaw = torch.cos(yaw).unsqueeze(1)
            sin_yaw = torch.sin(yaw).unsqueeze(1)
            
            vx = desired_speed * (direction[:, 0:1] * cos_yaw + direction[:, 1:2] * sin_yaw)
            vy = desired_speed * (-direction[:, 0:1] * sin_yaw + direction[:, 1:2] * cos_yaw)
        else:
            # 如果没有朝向信息，假设朝向+X / If no heading, assume facing +X
            vx = desired_speed * direction[:, 0:1]
            vy = desired_speed * direction[:, 1:2]
        
        nav_command = torch.cat([vx, vy, omega_z], dim=1)
        
        # 接近目标时减速 / Slow down when approaching target
        close_to_target = distance_to_target < 0.5
        nav_command[close_to_target.squeeze()] *= 0.3
        
        return nav_command
    
    def _quat_to_yaw(self, quat):
        """从四元数提取yaw角 / Extract yaw from quaternion
        
        Args:
            quat: (N, 4) [w, x, y, z] or [x, y, z, w] quaternion
            
        Returns:
            yaw: (N,) yaw angle in radians
        """
        # 假设四元数格式为 [w, x, y, z]
        # Isaac Lab通常使用这种格式
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        
        # yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = torch.atan2(siny_cosp, cosy_cosp)
        
        return yaw
    
    def _normalize_angle(self, angle):
        """归一化角度到[-pi, pi] / Normalize angle to [-pi, pi]"""
        return torch.atan2(torch.sin(angle), torch.cos(angle))
    
    def get_distance_to_target(self, current_pos):
        """获取到目标的距离 / Get distance to target"""
        if self.target_positions is None:
            return torch.zeros(self.num_envs, device=self.device)
        
        # 确保在同一设备 / Ensure on same device
        current_pos = current_pos.to(self.device)
        current_pos_2d = current_pos[:, :2]
        distance = torch.norm(self.target_positions - current_pos_2d, dim=1)
        return distance


class TerrainTraversalMetrics:
    """地形遍历评估指标类 / Terrain traversal evaluation metrics class"""
    
    def __init__(self, num_envs, target_distance, terrain_types=None):
        self.num_envs = num_envs
        self.target_distance = target_distance
        self.terrain_types = terrain_types or ["flat", "slope", "stairs", "rough"]
        
        # 初始化指标 / Initialize metrics
        self.reset()
        
    def reset(self):
        """重置所有指标 / Reset all metrics"""
        self.start_positions = None
        self.current_positions = None
        self.previous_positions = None
        # 确保张量在正确的设备上 / Ensure tensors on correct device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.total_distance = torch.zeros(self.num_envs, device=device)
        self.max_distance = torch.zeros(self.num_envs, device=device)
        self.distance_to_target = torch.zeros(self.num_envs, device=device)
        self.steps = 0
        self.success_count = 0
        
        # 步态平滑度指标 / Gait smoothness metrics
        self.velocity_changes = []
        self.orientation_changes = []
        self.contact_smoothness = []
        
        # 地形切换检测 / Terrain transition detection
        self.current_terrain = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.terrain_transitions = 0
        self.transition_smoothness = []
        
    def update(self, robot_pos, robot_vel, robot_ori, distance_to_target, contact_forces=None):
        """更新指标 / Update metrics"""
        # 确保所有输入都在同一设备 / Ensure all inputs on same device
        device = robot_pos.device
        
        if self.start_positions is None:
            self.start_positions = robot_pos.clone()
            self.previous_positions = robot_pos.clone()
            # 迁移其他张量到正确设备 / Migrate other tensors to correct device
            self.total_distance = self.total_distance.to(device)
            self.max_distance = self.max_distance.to(device)
            self.current_terrain = self.current_terrain.to(device)
            
        self.current_positions = robot_pos.clone()
        self.distance_to_target = distance_to_target.to(device)
        self.steps += 1
        
        # 计算累计距离 / Calculate cumulative distance
        step_distance = torch.norm(self.current_positions[:, :2] - self.previous_positions[:, :2], dim=1)
        self.total_distance += step_distance
        
        # 计算相对起点的直线距离 / Calculate straight-line distance from start
        current_distance = torch.norm(self.current_positions[:, :2] - self.start_positions[:, :2], dim=1)
        self.max_distance = torch.max(self.max_distance, current_distance)
        
        # 速度变化（平滑度指标）/ Velocity change (smoothness metric)
        vel_magnitude = torch.norm(robot_vel[:, :2], dim=1)
        self.velocity_changes.append(vel_magnitude.cpu().numpy())
        
        # 姿态变化（稳定性指标）/ Orientation change (stability metric)
        self.orientation_changes.append(robot_ori.cpu().numpy())
        
        # 接触力平滑度 / Contact force smoothness
        if contact_forces is not None:
            self.contact_smoothness.append(contact_forces.cpu().numpy())
        
        self.previous_positions = self.current_positions.clone()
        
    def check_success(self, tolerance=0.5):
        """检查是否成功到达目标 / Check if target is reached
        
        Args:
            tolerance: 到达目标的容差距离（米）
        """
        success = self.distance_to_target <= tolerance
        self.success_count = torch.sum(success).item()
        return success
    
    def compute_gait_smoothness(self):
        """计算步态平滑度 / Compute gait smoothness"""
        if len(self.velocity_changes) < 2:
            return 0.0
        
        vel_array = np.array(self.velocity_changes)
        vel_std = np.std(np.diff(vel_array, axis=0), axis=0).mean()
        
        if len(self.orientation_changes) > 1:
            ori_array = np.array(self.orientation_changes)
            ori_std = np.std(np.diff(ori_array, axis=0), axis=0).mean()
        else:
            ori_std = 0.0
        
        vel_score = max(0, min(100, 100 * (1 - vel_std / 1.0)))
        ori_score = max(0, min(100, 100 * (1 - ori_std / 0.5)))
        
        smoothness_score = (vel_score + ori_score) / 2
        return smoothness_score
    
    def get_summary(self):
        """获取评估摘要 / Get evaluation summary"""
        success_rate = (self.success_count / self.num_envs) * 100
        avg_distance_to_target = self.distance_to_target.mean().item()
        smoothness = self.compute_gait_smoothness()
        
        summary = {
            "总步数 / Total Steps": self.steps,
            "成功率 / Success Rate (%)": f"{success_rate:.2f}",
            "成功数量 / Success Count": f"{self.success_count}/{self.num_envs}",
           # "平均距目标距离 / Avg Distance to Target (m)": f"{avg_distance_to_target:.3f}",
            "平均行走距离 / Avg Distance Traveled (m)": f"{self.max_distance.mean().item():.3f}",
            "平均累计距离 / Avg Total Distance (m)": f"{self.total_distance.mean().item():.3f}",
            "步态平滑度 / Gait Smoothness (0-100)": f"{smoothness:.2f}",
            # "地形切换次数 / Terrain Transitions": self.terrain_transitions,
        }
        
        return summary
    
    def save_to_file(self, filepath):
        """保存指标到文件 / Save metrics to file"""
        summary = self.get_summary()
        
        detailed_metrics = {
            "summary": summary,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "detailed_data": {
                "per_env_distance_to_target": self.distance_to_target.cpu().numpy().tolist(),
                "per_env_total_distance": self.total_distance.cpu().numpy().tolist(),
                "velocity_history": [v.tolist() for v in self.velocity_changes[::10]],
            }
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(detailed_metrics, f, indent=2)
        
        print(f"[INFO] 指标已保存到 / Metrics saved to: {filepath}")


def main():
    """地形遍历测试 / Terrain traversal testing."""
    # 解析配置 / Parse configuration
    env_cfg: ManagerBasedRLEnvCfg = parse_env_cfg(
        task_name=args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs
    )
    # 1. 延长回合寿命 (例如设为 10000)
    if hasattr(env_cfg, "episode_length_s"):
        env_cfg.episode_length_s = 100.0  # 增加秒数
    if hasattr(env_cfg, "max_episode_length"):
        env_cfg.max_episode_length = 10000 # 增加步数

    agent_cfg: RslRlPpoAlgorithmMlpCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    env_cfg.seed = agent_cfg.seed

    # 指定日志实验目录 / Specify directory for logging experiments
    if args_cli.checkpoint_path is None:
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    else:
        resume_path = args_cli.checkpoint_path
    log_dir = os.path.dirname(resume_path)

    # 创建isaac环境 / Create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "terrain_traversal"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during testing.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)
    
    # load previously trained model
    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)
    encoder = ppo_runner.get_inference_encoder(device=env.unwrapped.device)

    # 导出策略到onnx / Export policy to onnx
    if EXPORT_POLICY:
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
        export_policy_as_jit(ppo_runner.alg.actor_critic, export_model_dir)
        print("Exported policy as jit script to: ", export_model_dir)
        export_mlp_as_onnx(
            ppo_runner.alg.actor_critic.actor, export_model_dir, "policy",
            ppo_runner.alg.actor_critic.num_actor_obs,
        )
        export_mlp_as_onnx(
            ppo_runner.alg.encoder, export_model_dir, "encoder",
            ppo_runner.alg.encoder.num_input_dim,
        )

    # 初始化导航控制器 / Initialize navigation controller
    nav_controller = NavigationController(
        num_envs=args_cli.num_envs,
        device=args_cli.device,
        navigation_mode=args_cli.navigation_mode
    )

    # 初始化评估指标 / Initialize evaluation metrics
    metrics = TerrainTraversalMetrics(
        num_envs=args_cli.num_envs,
        target_distance=args_cli.target_distance
    )

    # reset environment
    obs, obs_dict = env.get_observations()
    obs_history = obs_dict["observations"].get("obsHistory")
    obs_history = obs_history.flatten(start_dim=1)
    commands = obs_dict["observations"].get("commands")
    
    # 获取起始位置并设置目标 / Get start position and set target
    try:
        robot_pos = env.unwrapped.scene["robot"].data.root_pos_w
        robot_quat = env.unwrapped.scene["robot"].data.root_quat_w
        
        nav_controller.set_start(robot_pos)
        
        # 设置目标位置 / Set target position
        if args_cli.target_x is not None and args_cli.target_y is not None:
            # 使用绝对坐标
            target_pos = torch.tensor([[args_cli.target_x, args_cli.target_y]], 
                                     dtype=torch.float32, 
                                     device=robot_pos.device)
        else:
            # 默认：在起始位置的+X方向，距离为target_distance
            # Default: in +X direction from start, at target_distance
            target_pos = robot_pos[:, :2].clone()
            target_pos[:, 0] += args_cli.target_distance
        
        nav_controller.set_target(target_pos)
        
        # 计算实际距离 / Calculate actual distance
        actual_distance = torch.norm(target_pos[0] - robot_pos[0, :2]).item()
        
        print("\n" + "="*60)
        print("地形遍历测试配置 / Terrain Traversal Test Configuration")
        print("="*60)
        print(f"起点 / Start: ({robot_pos[0, 0]:.2f}, {robot_pos[0, 1]:.2f})")
        print(f"终点 / Target: ({target_pos[0, 0]:.2f}, {target_pos[0, 1]:.2f})")
        print(f"实际距离 / Actual Distance: {actual_distance:.2f} m")
        if args_cli.target_x is None and args_cli.target_y is None:
            print(f"设置距离 / Set Distance: {args_cli.target_distance} m (仅+X方向)")
        print(f"导航模式 / Navigation Mode: {args_cli.navigation_mode}")
        print(f"最大步数 / Max Steps: {args_cli.max_steps}")
        print(f"环境数量 / Number of Envs: {args_cli.num_envs}")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"[ERROR] Could not initialize navigation: {e}")
        return
    
    # simulate environment
    step_count = 0
    while simulation_app.is_running() and step_count < args_cli.max_steps:
        with torch.inference_mode():
            # 计算导航命令 / Compute navigation command
            nav_command = nav_controller.compute_navigation_command(robot_pos, robot_quat)
            
            # 根据导航模式修改命令或动作 / Modify commands or actions based on navigation mode
            if args_cli.navigation_mode == "command":
                # 修改命令输入 / Modify command input
                if commands is not None and commands.shape[-1] >= 3:
                    commands[:, :3] = nav_command
            
            # agent stepping
            est = encoder(obs_history)
            actions = policy(torch.cat((est, obs, commands), dim=-1).detach())
            
            if args_cli.navigation_mode == "direct":
                # 直接覆盖动作（需要根据具体动作空间调整）
                # 这里假设前3个动作对应线速度和角速度
                # actions[:, :3] = nav_command  # 谨慎使用
                pass
            
            # env stepping
            obs, _, _, infos = env.step(actions)
            obs_history = infos["observations"].get("obsHistory")
            obs_history = obs_history.flatten(start_dim=1)
            commands = infos["observations"].get("commands")
            
            # 获取机器人状态 / Get robot state
            try:
                robot_pos = env.unwrapped.scene["robot"].data.root_pos_w
                robot_vel = env.unwrapped.scene["robot"].data.root_lin_vel_w
                robot_quat = env.unwrapped.scene["robot"].data.root_quat_w
                

                
                # 计算到目标的距离 / Calculate distance to target
                distance_to_target = nav_controller.get_distance_to_target(robot_pos)
                
                # 更新指标 / Update metrics
                metrics.update(robot_pos, robot_vel, robot_quat, distance_to_target)
                
                # 每100步打印一次进度 / Print progress every 100 steps
                if step_count % 100 == 0:
                    avg_dist = distance_to_target.mean().item()
                    print(f"Step {step_count}/{args_cli.max_steps} | "
                          f"距离目标 / Distance to Target: {avg_dist:.2f}m | "
                          f"导航命令 / Nav Cmd: vx={nav_command[0,0]:.2f}, vy={nav_command[0,1]:.2f}, ω={nav_command[0,2]:.2f}")
                
            except Exception as e:
                print(f"[WARNING] Could not retrieve robot state: {e}")
            
            step_count += 1
            
            # 检查是否所有环境都成功 / Check if all envs succeeded
            if metrics.check_success(tolerance=0.5).all():
                print(f"\n[SUCCESS] 所有环境都到达目标! / All environments reached target at step {step_count}")
                break

    # 打印最终评估结果 / Print final evaluation results
    print("\n" + "="*60)
    print("地形遍历测试完成 / Terrain Traversal Test Completed")
    print("="*60)
    
    summary = metrics.get_summary()
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    print("="*60 + "\n")
    
    # 保存指标 / Save metrics
    if args_cli.save_metrics:
        metrics_file = os.path.join(log_dir, "terrain_traversal_metrics.json")
        metrics.save_to_file(metrics_file)
    
    # 评分分析 / Scoring analysis
    success_rate = float(summary["成功率 / Success Rate (%)"].replace('%', ''))
    smoothness = float(summary["步态平滑度 / Gait Smoothness (0-100)"])
    
    # print("评分分析 / Scoring Analysis:")
    # print(f"  通过率评分 / Pass Rate Score: {success_rate:.1f}/100")
    # print(f"  平滑度评分 / Smoothness Score: {smoothness:.1f}/100")
    # print(f"  综合评分 / Overall Score: {(success_rate * 0.6 + smoothness * 0.4):.1f}/100")
    # print("  (通过率权重60%, 平滑度权重40% / Pass rate 60%, Smoothness 40%)\n")

    # close the simulator
    env.close()


if __name__ == "__main__":
    EXPORT_POLICY = False
    main()
    simulation_app.close()