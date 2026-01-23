import torch
from torch import nn
import torch.nn.functional as F
from dataclasses import dataclass
from datetime import datetime
import random
import numpy as np
import gym
import tyro
import os
import sys
from tqdm import tqdm
import wandb

# 将项目根目录加入 sys.path，避免相对导入错误
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from rl_utils import ReplayBuffer, train_off_policy_agent

class ActorNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, action_bound):
        super().__init__() 
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, action_dim)
        # 使用 log_std 参数化并在前向中 clamp，提升数值稳定性
        self.log_std = nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound

    def forward(self, x):
        x = F.relu(self.fc1(x))
        mu = self.mu(x)
        # 将 log_std clamp 到合理范围，再取 exp 得到 std，避免 NaN/Inf
        log_std = torch.clamp(self.log_std(x), -20, 2)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()  # pre-tanh 值
        action = torch.tanh(u)
        # 使用 pre-tanh u 做 Jacobian 修正，并在动作维上求和，返回形状 [B,1]
        logprob = dist.log_prob(u) - torch.log(1 - torch.tanh(u).pow(2) + 1e-6)
        logprob = logprob.sum(dim=-1, keepdim=True)
        action = action * self.action_bound
        return action, logprob
        
class CriticNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q_value = self.fc_out(x)
        return q_value

class SAC:
    def __init__(self, state_dim, action_dim, action_bound, args):
        self.device = args.device
        self.gamma = args.gamma
        self.tau = args.tau
        self.alpha_entropy_tgt = args.alpha_entropy_tgt
        self.actor = ActorNet(state_dim, action_dim, args.hidden_dim, action_bound).to(args.device)
        self.critic1 = CriticNet(state_dim, action_dim, args.hidden_dim).to(args.device)
        self.critic2 = CriticNet(state_dim, action_dim, args.hidden_dim).to(args.device)
        self.critic1_tgt = CriticNet(state_dim, action_dim, args.hidden_dim).to(args.device)
        self.critic2_tgt = CriticNet(state_dim, action_dim, args.hidden_dim).to(args.device)
        self.critic1_tgt.load_state_dict(self.critic1.state_dict())
        self.critic2_tgt.load_state_dict(self.critic2.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=args.critic_lr)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=args.critic_lr)

        self.log_alpha = torch.tensor(np.log(args.init_alpha), dtype=torch.float).to(args.device)
        self.log_alpha.requires_grad = True
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=args.alpha_lr)

    def take_action(self, state):
        state = torch.tensor(state, dtype=torch.float).unsqueeze(0).to(self.device)
        action, _ = self.actor(state)
        # 返回动作维度向量，兼容多维连续动作
        return action.squeeze(0).detach().cpu().numpy()

    def soft_update(self, net, target_net):
        for para_tgt, para in zip(target_net.parameters(), net.parameters()):
            para_tgt.data.copy_(self.tau * para.data + (1 - self.tau) * para_tgt.data)

    def update(self, batch_dict):
        # 避免对已有 Tensor 再次 torch.tensor(...) 带来的警告与拷贝
        def to_float_tensor(x):
            return x.to(self.device, dtype=torch.float) if isinstance(x, torch.Tensor) \
                   else torch.as_tensor(x, dtype=torch.float, device=self.device)

        states = to_float_tensor(batch_dict['states'])
        actions = to_float_tensor(batch_dict['actions'])
        if actions.dim() == 1:
            actions = actions.view(-1, 1)
        rewards = to_float_tensor(batch_dict['rewards']).view(-1, 1)
        next_states = to_float_tensor(batch_dict['next_states'])
        dones = to_float_tensor(batch_dict['dones']).view(-1, 1)
        # 如为 GAIL 奖励，通常无需 Pendulum 的固定缩放，可按需关闭或改为轻微缩放
        # rewards = (rewards + 8.0) / 8.0

        with torch.no_grad():
            next_actions, next_logprobs = self.actor(next_states)  # next_logprobs 形状 [B,1]
            q1_next_tgt = self.critic1_tgt(next_states, next_actions)
            q2_next_tgt = self.critic2_tgt(next_states, next_actions)
            q_next_tgt = torch.min(q1_next_tgt, q2_next_tgt)
            q_next_tgt = q_next_tgt - self.log_alpha.exp() * next_logprobs
            q_tgt = rewards + self.gamma * (1 - dones) * q_next_tgt

        loss_critic1 = F.mse_loss(self.critic1(states, actions), q_tgt.detach())
        loss_critic2 = F.mse_loss(self.critic2(states, actions), q_tgt.detach())
        
        self.critic1_opt.zero_grad()
        loss_critic1.backward()
        self.critic1_opt.step()
        self.critic2_opt.zero_grad()
        loss_critic2.backward()
        self.critic2_opt.step()
        self.soft_update(self.critic1, self.critic1_tgt)
        self.soft_update(self.critic2, self.critic2_tgt)

        new_actions, logprobs = self.actor(states)  # logprobs 形状 [B,1]
        q1 = self.critic1(states, new_actions)
        q2 = self.critic2(states, new_actions)
        q = torch.min(q1, q2)
        loss_actor = (self.log_alpha.exp() * logprobs - q).mean()
        self.actor_opt.zero_grad()
        loss_actor.backward()
        self.actor_opt.step()

        loss_alpha = torch.mean(self.log_alpha.exp() * (-logprobs - self.alpha_entropy_tgt).detach())
        self.alpha_opt.zero_grad()
        loss_alpha.backward()
        self.alpha_opt.step()


class Discriminator(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x


class GAIL:
    def __init__(self, agent, state_dim, action_dim, hidden_dim, args):
        self.agent = agent
        self.discriminator = Discriminator(state_dim, action_dim, hidden_dim).to(args.device)
        self.optim_d = torch.optim.Adam(self.discriminator.parameters(), lr=args.lr_d)
        self.device = args.device

    def update(self, state_e, action_e, state_a, action_a, next_state, dones):
        state_e = torch.tensor(state_e, dtype=torch.float).to(self.device)
        action_e = torch.tensor(action_e, dtype=torch.float).to(self.device)
        state_a = torch.tensor(state_a, dtype=torch.float).to(self.device)
        action_a = torch.tensor(action_a, dtype=torch.float).to(self.device)

        expert_prob = self.discriminator(state_e, action_e)
        agent_prob = self.discriminator(state_a, action_a)
        loss_d = nn.BCELoss()(agent_prob, torch.zeros_like(agent_prob)) + \
                nn.BCELoss()(expert_prob, torch.ones_like(expert_prob))

        self.optim_d.zero_grad()
        loss_d.backward()
        self.optim_d.step()

        # 稳定的 GAIL 奖励：-log(1 - D(s,a))，并裁剪防止爆炸；保持为张量传入 SAC
        rewards = (-torch.log(1 - agent_prob + 1e-7)).clamp(max=10.0).detach()
        transition_dict = {
            'states': state_a,
            'actions': action_a,
            'rewards': rewards,
            'next_states': next_state,
            'dones': dones
        }
        self.agent.update(transition_dict)

def sample_expert_data(agent, env, episodes):
    states = []
    actions = []
    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            action = agent.take_action(state)
            next_state, reward, done, _ = env.step(action)
            states.append(state)
            actions.append(action)
            state = next_state
    return np.array(states), np.array(actions)

@dataclass
class Args:
    wandb_project: str = 'Policy Based RL' # wandb project name
    exp_para: str = 'base' # experiment parameter name
    exp_name: str = f"{os.path.basename(__file__).rstrip('.py')}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    seed: int = 0
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    env_id: str = 'Pendulum-v1'
    num_episodes: int = 100
    hidden_dim: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 3e-3
    alpha_lr: float = 3e-4
    lr_d: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005
    buffer_size: int = 100000
    minimal_size: int = 3000
    batch_size: int = 64
    alpha_entropy_tgt: float = -3.0 # -action_dim
    init_alpha: float = 0.01
    sample_episodes: int = 100
    gail_batch: int = 640
    gail_episodes: int = 300

if __name__ == "__main__":
    args = tyro.cli(Args)
    env = gym.make(args.env_id)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_bound = env.action_space.high[0]
    alpha_entropy_tgt = -env.action_space.shape[0]
    args.alpha_entropy_tgt = alpha_entropy_tgt

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env.seed(args.seed)
 
    replay_buffer = ReplayBuffer(args.buffer_size)
    gail_rb = ReplayBuffer(args.buffer_size)
    agent = SAC(state_dim, action_dim, action_bound, args)
    returns = train_off_policy_agent(env, agent, replay_buffer, args)
    # 将sac作为专家，采集专家数据
    expert_states, expert_actions = sample_expert_data(agent, env, args.sample_episodes)

    gail_agent = SAC(state_dim, action_dim, action_bound, args)
    gail = GAIL(gail_agent, state_dim, action_dim, args.hidden_dim, args)

    iter = 0
    with tqdm(total=args.gail_episodes, desc="GAIL Training") as pbar:
        for i in range(args.gail_episodes):
            episode_reward = 0.0
            done = False
            state = env.reset()
            while not done:
                action = gail_agent.take_action(state)
                next_state, reward, done, _ = env.step(action) # 此处的reward不使用，模拟无法获得奖励信息的环境
                gail_rb.add(state, action, reward, next_state, done)
                state = next_state
                episode_reward += reward
                if gail_rb.size() > args.minimal_size:
                    states_a, actions_a, rewards_a, next_states, dones = gail_rb.sample(args.gail_batch)
                    sample_indices = np.random.randint(0, expert_states.shape[0], size=args.gail_batch)
                    gail.update(expert_states[sample_indices], expert_actions[sample_indices], 
                                states_a, actions_a, next_states, dones)

                iter += 1
            wandb.log({'gail rewards': episode_reward}, step = iter)
            pbar.set_postfix({'episode_reward': episode_reward})
            pbar.update(1)
