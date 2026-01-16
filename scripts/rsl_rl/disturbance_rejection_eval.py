"""2.3 抗干扰鲁棒性测试脚本 / Disturbance Rejection Evaluation Script for 2.3 Task"""

import argparse
import numpy as np
import time
import os
import json
from datetime import datetime
from typing import Optional, Dict, List, Tuple

from isaaclab.app import AppLauncher
import cli_args  # isort: skip

# 添加抗干扰测试专用参数
parser = argparse.ArgumentParser(description="Evaluate 2.3 Disturbance Rejection Task.")
parser.add_argument("--task", type=str, default="Isaac-Limx-PF-Blind-Flat-v0", help="Task name")
parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to trained model checkpoint")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments")
parser.add_argument("--min_impulse", type=float, default=50.0, help="Minimum impulse to test (Ns)")
parser.add_argument("--max_impulse", type=float, default=200.0, help="Maximum impulse to test (Ns)")
parser.add_argument("--num_tests", type=int, default=20, help="Number of random disturbance tests")
parser.add_argument("--direction", choices=['forward', 'backward', 'left', 'right', 'random'], 
                   default='random', help="Disturbance direction")
parser.add_argument("--force_duration", type=float, default=0.1, 
                   help="Force application duration in seconds")
parser.add_argument("--recovery_threshold", type=float, default=0.3,
                   help="Recovery threshold for roll/pitch stability (rad)")
parser.add_argument("--max_recovery_time", type=float, default=5.0,
                   help="Maximum recovery time in seconds")
parser.add_argument("--stable_duration", type=float, default=2.0,
                   help="Stable walking duration before disturbance (seconds)")
parser.add_argument("--output_dir", type=str, default="logs/disturbance_rejection_eval",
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


class RandomDisturbanceController:
    """随机干扰控制器 - 施加随机大小的推力"""
    def __init__(self, min_impulse=50.0, max_impulse=200.0, num_tests=20, 
                 direction='random', force_duration=1):
        self.min_impulse = min_impulse  # 最小冲量 (Ns)
        self.max_impulse = max_impulse  # 最大冲量 (Ns)
        self.num_tests = num_tests      # 测试次数
        self.direction = direction      # 推力方向
        self.force_duration = force_duration  # 力作用时间 (s)
        
        self.test_count = 0
        self.current_test = 0
        self.test_completed = False
        
        # 生成随机冲量序列
        self.impulse_sequence = np.random.uniform(min_impulse, max_impulse, num_tests)
        self.impulse_sequence.sort()  # 从小到大排序，便于分析
        
    def get_next_test(self) -> Optional[Dict]:
        """获取下一个测试的配置"""
        if self.current_test >= self.num_tests:
            self.test_completed = True
            return None
        
        impulse = self.impulse_sequence[self.current_test]
        self.current_test += 1
        
        return {
            'test_id': self.current_test,
            'impulse': impulse,
            'direction': self.direction
        }
    
    def get_force_vector(self, impulse: float, device='cuda:0') -> torch.Tensor:
        """根据冲量和方向计算力向量"""
        # 力 = 冲量 / 作用时间
        force_magnitude = impulse / self.force_duration
        
        if self.direction == 'forward':
            force_vector = [force_magnitude, 0.0, 0.0]
        elif self.direction == 'backward':
            force_vector = [-force_magnitude, 0.0, 0.0]
        elif self.direction == 'left':
            force_vector = [0.0, force_magnitude, 0.0]
        elif self.direction == 'right':
            force_vector = [0.0, -force_magnitude, 0.0]
        else:  # random - 随机水平方向
            angle = np.random.uniform(0, 2 * np.pi)
            force_vector = [
                force_magnitude * np.cos(angle),
                force_magnitude * np.sin(angle),
                0.0  # z方向为0，保持水平推力
            ]
        
        return torch.tensor([force_vector], dtype=torch.float32, device=device)
    
    def get_test_info(self) -> Dict:
        """获取测试信息"""
        return {
            'min_impulse': self.min_impulse,
            'max_impulse': self.max_impulse,
            'num_tests': self.num_tests,
            'direction': self.direction,
            'force_duration': self.force_duration,
            'completed_tests': self.current_test,
            'total_tests': self.num_tests,
            'impulse_sequence': self.impulse_sequence.tolist()
        }
    
    def reset(self):
        """重置控制器"""
        self.current_test = 0
        self.test_completed = False
        # 重新生成随机冲量序列
        self.impulse_sequence = np.random.uniform(self.min_impulse, self.max_impulse, self.num_tests)
        self.impulse_sequence.sort()


class DisturbanceMetrics:
    """抗干扰性能指标记录器"""
    def __init__(self, recovery_threshold=0.3, max_recovery_time=5.0):
        self.recovery_threshold = recovery_threshold  # 恢复阈值 (rad)
        self.max_recovery_time = max_recovery_time    # 最大恢复时间 (s)
        
        # 测试结果记录
        self.test_results = []  # 每个测试的结果
        self.disturbance_history = []  # 每次干扰的详细数据
        
        # 统计信息
        self.max_survived_impulse = 0.0
        self.total_tests = 0
        self.successful_tests = 0
        self.failed_tests = 0
        
    def record_disturbance_event(self, test_id: int, impulse: float, direction: str,
                                disturbance_time: float):
        """记录一次干扰事件"""
        event = {
            'test_id': test_id,
            'impulse': impulse,
            'direction': direction,
            'disturbance_time': disturbance_time,
            'recovery_start': time.time(),
            'recovery_data': [],  # 恢复过程中的数据
            'completed': False,
            'survived': False,
            'recovery_time': None
        }
        self.disturbance_history.append(event)
        return len(self.disturbance_history) - 1  # 返回事件ID
    
    def update_recovery_data(self, event_id: int, roll: float, pitch: float):
        """更新恢复过程数据"""
        if event_id < len(self.disturbance_history):
            event = self.disturbance_history[event_id]
            if not event['completed']:
                event['recovery_data'].append({
                    'time': time.time() - event['recovery_start'],
                    'roll': roll,
                    'pitch': pitch
                })
    
    def complete_disturbance_event(self, event_id: int, survived: bool, 
                                  terminated: bool, recovery_time: Optional[float] = None):
        """完成一次干扰事件记录"""
        if event_id < len(self.disturbance_history):
            event = self.disturbance_history[event_id]
            event['completed'] = True
            event['survived'] = survived
            event['terminated'] = terminated
            event['recovery_time'] = recovery_time
            
            # 汇总到测试结果
            self.test_results.append({
                'test_id': event['test_id'],
                'impulse': event['impulse'],
                'direction': event['direction'],
                'survived': survived,
                'terminated': terminated,
                'recovery_time': recovery_time if survived else None,
                'disturbance_time': event['disturbance_time']
            })
            
            self.total_tests += 1
            if survived:
                self.successful_tests += 1
                self.max_survived_impulse = max(self.max_survived_impulse, event['impulse'])
            else:
                self.failed_tests += 1
    
    def calculate_recovery_time(self, event_id: int, current_roll: float, current_pitch: float) -> Optional[float]:
        """计算恢复时间"""
        if event_id >= len(self.disturbance_history):
            return None
        
        event = self.disturbance_history[event_id]
        if not event['completed']:
            # 检查是否达到稳定
            roll_abs = abs(current_roll)
            pitch_abs = abs(current_pitch)
            
            if roll_abs < self.recovery_threshold and pitch_abs < self.recovery_threshold:
                recovery_time = time.time() - event['recovery_start']
                if recovery_time < self.max_recovery_time:
                    return recovery_time
        
        return None
    
    def calculate_metrics(self) -> Dict:
        """计算2.3任务的评分指标"""
        if not self.test_results:
            return self._empty_metrics()
        
        # 筛选成功的测试
        successful_tests = [r for r in self.test_results if r['survived']]
        failed_tests = [r for r in self.test_results if not r['survived']]
        
        # 基本统计
        success_rate = self.successful_tests / max(self.total_tests, 1)
        
        # 冲量统计
        impulses = [r['impulse'] for r in self.test_results]
        avg_impulse = float(np.mean(impulses))
        max_impulse = float(np.max(impulses))
        
        # 成功测试的恢复时间统计
        if successful_tests:
            recovery_times = [r['recovery_time'] for r in successful_tests if r['recovery_time'] is not None]
            avg_recovery_time = float(np.mean(recovery_times)) if recovery_times else None
            min_recovery_time = float(np.min(recovery_times)) if recovery_times else None
            max_recovery_time = float(np.max(recovery_times)) if recovery_times else None
        else:
            avg_recovery_time = min_recovery_time = max_recovery_time = None
        
        # 失败测试的冲量统计
        if failed_tests:
            failed_impulses = [r['impulse'] for r in failed_tests]
            avg_failed_impulse = float(np.mean(failed_impulses))
            min_failed_impulse = float(np.min(failed_impulses))
        else:
            avg_failed_impulse = min_failed_impulse = None
        
        # 鲁棒性分数（成功率 * 平均承受冲量 / 平均恢复时间）
        if avg_recovery_time and avg_recovery_time > 0:
            robustness_score = success_rate * self.max_survived_impulse / avg_recovery_time
        else:
            robustness_score = success_rate * self.max_survived_impulse
        
        return {
            # 基本统计
            'total_tests': self.total_tests,
            'successful_tests': self.successful_tests,
            'failed_tests': self.failed_tests,
            'success_rate': success_rate,
            
            # 冲量统计
            'max_survived_impulse': self.max_survived_impulse,
            'avg_impulse': avg_impulse,
            'max_impulse': max_impulse,
            'avg_failed_impulse': avg_failed_impulse,
            'min_failed_impulse': min_failed_impulse,
            
            # 恢复时间统计
            'avg_recovery_time': avg_recovery_time,
            'min_recovery_time': min_recovery_time,
            'max_recovery_time': max_recovery_time,
            
            # 综合评分
            'robustness_score': robustness_score,
            
            # 测试配置
            'recovery_threshold': self.recovery_threshold,
            'max_recovery_time': self.max_recovery_time
        }
    
    def _empty_metrics(self) -> Dict:
        """空数据时的默认指标"""
        return {
            'total_tests': 0,
            'successful_tests': 0,
            'failed_tests': 0,
            'success_rate': 0.0,
            'max_survived_impulse': 0.0,
            'avg_impulse': 0.0,
            'max_impulse': 0.0,
            'avg_failed_impulse': None,
            'min_failed_impulse': None,
            'avg_recovery_time': None,
            'min_recovery_time': None,
            'max_recovery_time': None,
            'robustness_score': 0.0
        }
    
    def print_summary(self):
        """打印评估摘要"""
        metrics = self.calculate_metrics()
        
        print("\n" + "="*70)
        print("2.3 抗干扰鲁棒性测试 - 评估结果")
        print("="*70)
        
        if self.total_tests == 0:
            print("❌ 无有效测试数据")
            return
        
        print(f"总测试次数: {metrics['total_tests']}")
        print(f"成功次数: {metrics['successful_tests']}")
        print(f"失败次数: {metrics['failed_tests']}")
        print(f"成功率: {metrics['success_rate']:.2%}")
        
        print("\n" + "-"*70)
        print("1. 冲量承受能力:")
        print(f"   • 最大承受冲量: {metrics['max_survived_impulse']:.1f} Ns")
        print(f"   • 平均测试冲量: {metrics['avg_impulse']:.1f} Ns")
        if metrics['avg_failed_impulse']:
            print(f"   • 失败测试平均冲量: {metrics['avg_failed_impulse']:.1f} Ns")
            print(f"   • 最小失败冲量: {metrics['min_failed_impulse']:.1f} Ns")
        
        print("\n2. 恢复速度:")
        if metrics['avg_recovery_time']:
            print(f"   • 平均恢复时间: {metrics['avg_recovery_time']:.3f} 秒")
            print(f"   • 最短恢复时间: {metrics['min_recovery_time']:.3f} 秒")
            print(f"   • 最长恢复时间: {metrics['max_recovery_time']:.3f} 秒")
            print(f"   • 恢复阈值: {self.recovery_threshold:.2f} rad")
        else:
            print("   • 无有效恢复时间数据")
        
        print("\n3. 鲁棒性评分:")
        print(f"   • 鲁棒性分数: {metrics['robustness_score']:.2f}")
        
        print("\n" + "-"*70)
        print("性能评级:")
        
        # 根据2.3任务评分标准评级
        impulse_grade = self._grade_impulse(metrics['max_survived_impulse'])
        recovery_grade = self._grade_recovery(metrics['avg_recovery_time'])
        success_grade = self._grade_success_rate(metrics['success_rate'])
        overall_grade = self._grade_overall(impulse_grade, recovery_grade, success_grade)
        
        print(f"   • 抗冲量能力: {impulse_grade}")
        print(f"   • 恢复速度: {recovery_grade}")
        print(f"   • 成功率: {success_grade}")
        print(f"   • 总体评级: {overall_grade}")
        
        print("="*70)
    
    def _grade_impulse(self, max_impulse: float) -> str:
        """根据最大冲量评级"""
        if max_impulse >= 150:
            return "优秀 (A)"
        elif max_impulse >= 100:
            return "良好 (B)"
        elif max_impulse >= 50:
            return "及格 (C)"
        else:
            return "不及格 (D)"
    
    def _grade_recovery(self, avg_recovery_time: Optional[float]) -> str:
        """根据恢复时间评级"""
        if avg_recovery_time is None:
            return "无数据"
        elif avg_recovery_time < 1.0:
            return "优秀 (A)"
        elif avg_recovery_time < 2.0:
            return "良好 (B)"
        elif avg_recovery_time < 3.0:
            return "及格 (C)"
        else:
            return "不及格 (D)"
    
    def _grade_success_rate(self, success_rate: float) -> str:
        """根据成功率评级"""
        if success_rate >= 0.8:
            return "优秀 (A)"
        elif success_rate >= 0.6:
            return "良好 (B)"
        elif success_rate >= 0.4:
            return "及格 (C)"
        else:
            return "不及格 (D)"
    
    def _grade_overall(self, impulse_grade: str, recovery_grade: str, success_grade: str) -> str:
        """综合评级"""
        # 取最低的等级作为总体评级
        grade_map = {'A': 4, 'B': 3, 'C': 2, 'D': 1, '无数据': 0}
        
        impulse_score = grade_map[impulse_grade.split(' ')[1][1]]
        recovery_score = grade_map[recovery_grade.split(' ')[1][1] if ' ' in recovery_grade else 0]
        success_score = grade_map[success_grade.split(' ')[1][1]]
        
        overall_score = min(impulse_score, recovery_score, success_score)
        overall_map = {4: "优秀 (A)", 3: "良好 (B)", 2: "及格 (C)", 1: "不及格 (D)", 0: "无数据"}
        
        return overall_map[overall_score]
    
    def save_results(self, output_dir: str, disturbance_controller=None):
        """保存评估结果"""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        metrics = self.calculate_metrics()
        
        # 保存指标为JSON
        results_file = os.path.join(output_dir, f"disturbance_results_{timestamp}.json")
        results_data = {
            'timestamp': timestamp,
            'metrics': metrics,
            'test_config': {
                'min_impulse': args_cli.min_impulse,
                'max_impulse': args_cli.max_impulse,
                'num_tests': args_cli.num_tests,
                'direction': args_cli.direction,
                'force_duration': args_cli.force_duration,
                'recovery_threshold': args_cli.recovery_threshold,
                'max_recovery_time': args_cli.max_recovery_time,
                'stable_duration': args_cli.stable_duration
            },
            'detailed_results': self.test_results,
            'disturbance_events': self.disturbance_history
        }
        
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2, default=self._json_serializer)
        
        print(f"[保存] 评估结果已保存至: {results_file}")
        return results_file
    
    def _json_serializer(self, obj):
        """JSON序列化辅助函数"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        else:
            raise TypeError(f"Type {type(obj)} not serializable")


def apply_external_force_to_base(env, force_vector: torch.Tensor) -> bool:    
    """向机器人基座施加外力"""    
    try:    
        robot = env.unwrapped.scene["robot"]    
          
        # 确保力向量在正确的设备上  
        if force_vector.device != robot.device:  
            force_vector = force_vector.to(robot.device)  
          
        # 创建零力矩张量  
        zero_torque = torch.zeros_like(force_vector)  
          
        # 清除之前的外力  
        robot._external_force_b *= 0  
        robot._external_torque_b *= 0  
          
        # 施加新外力到基座 (base_Link)  
        robot.set_external_force_and_torque(  
            force_vector,   
            zero_torque,   
            env_ids=torch.tensor([0], device=robot.device),  # 只对第一个环境施加力  
            body_ids=torch.tensor([0], device=robot.device)   # base_Link的索引  
        )    
          
        # 立即写入仿真    
        robot.write_data_to_sim()    
          
        print(f"[调试] 成功施加外力: {force_vector}")  
        return True    
          
    except Exception as e:    
        print(f"[错误] 施加外力失败: {e}")  
        import traceback  
        traceback.print_exc()  
        return False


def extract_orientation_from_observations(infos: dict) -> Optional[torch.Tensor]:  
    """从观测数据中提取机器人姿态（roll, pitch）"""  
    try:  
        # 从observations中获取policy观测  
        if "observations" in infos:  
            obs_dict = infos["observations"]  
              
            # 尝试从policy观测获取姿态信息  
            if "policy" in obs_dict:  
                policy_obs = obs_dict["policy"]  
                # policy_obs通常包含: [base_ang_vel, proj_gravity, joint_pos, joint_vel, last_action, ...]  
                if policy_obs.shape[1] >= 2:  
                    # 使用重力投影来推算roll和pitch  
                    # proj_gravity通常是第2个观测项（索引1）  
                    gravity = policy_obs[:, 1:2] if policy_obs.shape[1] > 1 else policy_obs[:, :1]  
                      
                    # 如果重力投影是3维，取前两个分量  
                    if gravity.shape[1] >= 2:  
                        return gravity[:, :2]  # [roll, pitch]  
                    else:  
                        # 如果只有1维，创建一个假的pitch  
                        return torch.cat([gravity, torch.zeros_like(gravity)], dim=1)  
          
        # 备用方案：尝试从其他键获取姿态  
        for key in infos:  
            if key != "observations":  
                data = infos[key]  
                if hasattr(data, 'shape') and len(data.shape) >= 2 and data.shape[1] >= 2:  
                    return data[:, :2]  
                      
    except Exception as e:  
        print(f"[警告] 姿态提取失败: {e}")  
      
    return None


def test_single_disturbance(env, policy, encoder, test_config: Dict,
                           metrics: DisturbanceMetrics, disturbance_controller: RandomDisturbanceController, stable_duration: float = 2.0) -> bool:
    """测试单个随机干扰"""
    env_device = env.unwrapped.device
    
    # 重置环境
    obs, obs_dict = env.get_observations()
    obs_history = obs_dict["observations"].get("obsHistory")
    if obs_history is not None:
        obs_history = obs_history.flatten(start_dim=1)
    
    # 初始命令（零速度）
    commands = torch.zeros((env.unwrapped.scene.num_envs, 3), device=env_device)
    
    test_id = test_config['test_id']
    impulse = test_config['impulse']
    direction = test_config['direction']
    
    print(f"\n[测试 #{test_id}] 冲量: {impulse:.1f} Ns, 方向: {direction}")
    
    # 阶段1：稳定行走
    print(f"  阶段1: 稳定行走 ({stable_duration}秒)")
    stable_start_time = time.time()
    stable_steps = 0
    
    step_count = 0
    disturbance_applied = False
    active_event_id = None
    
    try:
        while not disturbance_applied:
            with torch.inference_mode():
                # 策略推理
                if obs_history is not None:
                    est = encoder(obs_history)
                    actions = policy(torch.cat((est, obs, commands), dim=-1).detach())
                else:
                    actions = policy(torch.cat((obs, commands), dim=-1).detach())
                
                # 环境步进
                obs, _, terminated, infos = env.step(actions)
                if obs_history is not None:
                    obs_history = infos["observations"].get("obsHistory")
                    if obs_history is not None:
                        obs_history = obs_history.flatten(start_dim=1)
                
                # 检查是否在稳定阶段摔倒
                if terminated[0].item():
                    print(f"  警告: 稳定行走阶段摔倒！跳过此测试")
                    return False
                
                step_count += 1
                stable_steps += 1
                
                # 检查是否达到稳定时间
                current_time = time.time()
                if current_time - stable_start_time >= stable_duration:
                    # 记录干扰事件
                    active_event_id = metrics.record_disturbance_event(
                        test_id, impulse, direction, current_time
                    )
                    
                    # 施加干扰
                    # 确保力向量格式正确  
                    force_vector = disturbance_controller.get_force_vector(impulse, env_device)  
                    print(f"[调试] 创建的力向量: {force_vector}, 设备: {force_vector.device}")
                    
                    print(f"  阶段2: 施加干扰")
                    success = apply_external_force_to_base(env, force_vector)
                    if not success:
                        print(f"  错误: 施加干扰失败")
                        return False
                    
                    disturbance_applied = True
                    disturbance_time = current_time

        # 在施加干扰后立即清除外力  
        if disturbance_applied:  
            # 清除外力，让机器人自然恢复  
            robot = env.unwrapped.scene["robot"]  
            robot.set_external_force_and_torque(  
                torch.zeros((1, 3), device=env_device),  
                torch.zeros((1, 3), device=env_device)  
            )  
            robot.write_data_to_sim()  
            print(f"  干扰施加完成，清除额外外力")
        
        # 阶段2：恢复监测
        print(f"  阶段3: 恢复监测 (最长{args_cli.max_recovery_time}秒)")
        recovery_start_time = time.time()
        
        while True:
            with torch.inference_mode():
                # 策略推理
                if obs_history is not None:
                    est = encoder(obs_history)
                    actions = policy(torch.cat((est, obs, commands), dim=-1).detach())
                else:
                    actions = policy(torch.cat((obs, commands), dim=-1).detach())
                
                # 环境步进
                obs, _, terminated, infos = env.step(actions)
                if obs_history is not None:
                    obs_history = infos["observations"].get("obsHistory")
                    if obs_history is not None:
                        obs_history = obs_history.flatten(start_dim=1)
                
                step_count += 1
                
                # 提取姿态数据
                orientation = extract_orientation_from_observations(infos)
                current_roll = orientation[0, 0].item() if orientation is not None else 0
                current_pitch = orientation[0, 1].item() if orientation is not None else 0
                
                # 更新恢复数据
                if active_event_id is not None:
                    metrics.update_recovery_data(active_event_id, current_roll, current_pitch)
                
                # 检查是否摔倒（使用环境返回的terminated信号）
                if terminated[0].item():
                    print(f"  结果: 摔倒！")
                    metrics.complete_disturbance_event(
                        active_event_id, survived=False, terminated=True
                    )
                    return False
                
                # 检查恢复时间
                recovery_time = metrics.calculate_recovery_time(
                    active_event_id, current_roll, current_pitch
                )
                
                if recovery_time is not None:
                    print(f"  结果: 恢复成功！恢复时间: {recovery_time:.3f}秒")
                    print(f"        最终姿态: roll={current_roll:.3f}, pitch={current_pitch:.3f}")
                    metrics.complete_disturbance_event(
                        active_event_id, survived=True, terminated=False, recovery_time=recovery_time
                    )
                    return True
                
                # 检查是否超时
                current_time = time.time()
                if current_time - recovery_start_time > args_cli.max_recovery_time:
                    print(f"  结果: 恢复超时！")
                    metrics.complete_disturbance_event(
                        active_event_id, survived=False, terminated=False
                    )
                    return False
                
                # 定期打印状态
                if step_count % 20 == 0:
                    elapsed = current_time - recovery_start_time
                    print(f"    恢复中... t={elapsed:.1f}s, roll={current_roll:.3f}, pitch={current_pitch:.3f}")
    
    except KeyboardInterrupt:
        print("\n[中断] 用户中断测试")
        return False
    except Exception as e:
        print(f"[错误] 测试过程中出现异常: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主评估函数"""
    print("="*70)
    print("2.3 抗干扰鲁棒性测试 - 随机冲量测试")
    print("="*70)
    
    # 解析环境配置
    env_cfg: ManagerBasedRLEnvCfg = parse_env_cfg(
        task_name=args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs
    )
    
    # 指定日志目录
    if args_cli.checkpoint_path is None:
        log_root_path = os.path.join("logs", "rsl_rl", "disturbance_rejection_eval")
        log_root_path = os.path.abspath(log_root_path)
        resume_path = get_checkpoint_path(log_root_path, "latest", "latest")
    else:
        resume_path = args_cli.checkpoint_path
    log_dir = os.path.dirname(resume_path)
    
    # 创建环境
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "disturbance_rejection"),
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
    
    # 获取环境设备
    env_device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]
    num_envs = env.unwrapped.scene.num_envs
    commands = torch.zeros((num_envs, 3), device=env_device)
    print(f"[设备] 环境运行在: {env_device}")
    
    # 加载模型
    print(f"[加载] 从检查点加载模型: {resume_path}")
    agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)
    
    # 获取推理策略
    policy = ppo_runner.get_inference_policy(device=env_device)
    encoder = ppo_runner.get_inference_encoder(device=env_device)
    
    # 初始化随机干扰控制器
    disturbance_controller = RandomDisturbanceController(
        min_impulse=args_cli.min_impulse,
        max_impulse=args_cli.max_impulse,
        num_tests=args_cli.num_tests,
        direction=args_cli.direction,
        force_duration=args_cli.force_duration
    )
    
    # 初始化性能记录器
    metrics = DisturbanceMetrics(
        recovery_threshold=args_cli.recovery_threshold,
        max_recovery_time=args_cli.max_recovery_time
    )
    
    print("\n[配置] 测试参数:")
    print(f"  冲量范围: {args_cli.min_impulse} - {args_cli.max_impulse} Ns")
    print(f"  测试次数: {args_cli.num_tests}")
    print(f"  干扰方向: {args_cli.direction}")
    print(f"  力作用时间: {args_cli.force_duration} s")
    print(f"  稳定时间: {args_cli.stable_duration} s")
    print(f"  恢复阈值: {args_cli.recovery_threshold} rad")
    print(f"  最大恢复时间: {args_cli.max_recovery_time} s")
    
    print("\n[开始] 随机干扰测试...")
    print(f"冲量序列: {disturbance_controller.impulse_sequence}")
    
    # 随机测试循环
    test_count = 0
    successful_tests = 0
    
    try:
        while not disturbance_controller.test_completed:
            # 获取下一个测试配置
            test_config = disturbance_controller.get_next_test()
            if test_config is None:
                break
            
            test_count += 1
            print(f"\n{'='*60}")
            print(f"进度: {test_count}/{args_cli.num_tests}")
            print(f"{'='*60}")
            
            # 执行单个测试
            survived = test_single_disturbance(
                env, policy, encoder, test_config,
                metrics, disturbance_controller, stable_duration=args_cli.stable_duration
            )
            
            if survived:
                successful_tests += 1
                print(f"[通过] 测试 #{test_count} 通过")
            else:
                print(f"[失败] 测试 #{test_count} 失败")
            
            # 短暂暂停，确保环境稳定
            if test_count < args_cli.num_tests:
                print(f"  准备下一个测试...")
                time.sleep(1.0)
    
    except KeyboardInterrupt:
        print("\n[中断] 用户中断测试")
    except Exception as e:
        print(f"[错误] 测试过程中出现异常: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 输出评估结果
        print("\n" + "="*70)
        print("测试完成")
        print("="*70)
        
        metrics.print_summary()
        
        # 保存结果
        if args_cli.output_dir:
            output_path = metrics.save_results(args_cli.output_dir, disturbance_controller)
            print(f"[保存] 结果文件: {output_path}")
        
        # 关闭环境
        env.close()
        print("[完成] 环境已关闭")


if __name__ == "__main__":
    # 运行评估
    main()
    
    # 关闭仿真应用
    simulation_app.close()