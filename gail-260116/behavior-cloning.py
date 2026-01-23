import torch
from torch import nn
import torch.nn.functional as F
from dataclasses import dataclass
import os
from datetime import datetime
import gym
import tyro
import random
import numpy as np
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
        self.std = nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound

    def forward(self, x):
        x = F.relu(self.fc1(x))
        mu = self.mu(x)
        std = F.softplus(self.std(x))
        dist = torch.distributions.Normal(mu, std)
        rsample_a = dist.rsample() # a = mu + std * N(0,1): 重采样，使action可导
        action = torch.tanh(rsample_a) 
        # 对logprob进行概率修正，参考sac论文附录C
        logprob = dist.log_prob(rsample_a) - torch.log(1 - torch.tanh(action).pow(2) + 1e-7)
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
        return [action.item()]

    def soft_update(self, net, target_net):
        for para_tgt, para in zip(target_net.parameters(), net.parameters()):
            para_tgt.data.copy_(self.tau * para.data + (1 - self.tau) * para_tgt.data)

    def update(self, batch_dict):
        states = torch.tensor(batch_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(batch_dict['actions'], dtype=torch.float).view(-1, 1).to(self.device)
        rewards = torch.tensor(batch_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(batch_dict['next_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(batch_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)
        rewards = (rewards + 8.0) / 8.0 # [-16, 0] --> [-1, 1]

        with torch.no_grad():
            next_actions, next_logprobs = self.actor(next_states)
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

        new_actions, logprobs = self.actor(states)
        q1 = self.critic1(states, new_actions)
        q2 = self.critic2(states, new_actions)
        q = torch.min(q1, q2)
        loss_actor = self.log_alpha.exp() * logprobs - q
        loss_actor = loss_actor.mean()
        self.actor_opt.zero_grad()
        loss_actor.backward()
        self.actor_opt.step()

        loss_alpha = torch.mean(self.log_alpha.exp() * (-logprobs - self.alpha_entropy_tgt).detach())
        self.alpha_opt.zero_grad()
        loss_alpha.backward()
        self.alpha_opt.step()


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

class BehaviorCloning:
    def __init__(self, state_dim, action_dim, hidden_dim, action_bound, args):
        self.device = args.device
        self.policy = ActorNet(state_dim, action_dim, hidden_dim, action_bound).to(args.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr = args.actor_lr)

    def take_action(self, state):
        state = torch.tensor(state, dtype=torch.float).unsqueeze(0).to(self.device)
        action, _ = self.policy(state)
        return [action.item()]

    def learn(self, states, actions):
        states = torch.tensor(states, dtype=torch.float).to(self.device)
        actions = torch.tensor(actions, dtype=torch.float).view(-1, 1).to(self.device)
        pred_actions, _ = self.policy(states)
        loss = F.mse_loss(pred_actions, actions)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

def test_agent(agent, env):
    state = env.reset()
    done = False
    reward_sum = 0
    while not done:
        action = agent.take_action(state)
        next_state, reward, done, _ = env.step(action)
        reward_sum += reward
        state = next_state
    return reward_sum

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
    gamma: float = 0.99
    tau: float = 0.005
    buffer_size: int = 100000
    minimal_size: int = 1000
    batch_size: int = 64
    alpha_entropy_tgt: float = -3.0 # -action_dim
    init_alpha: float = 0.01
    sample_episodes: int = 100
    bc_learn_iter: int = 100000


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
    agent = SAC(state_dim, action_dim, action_bound, args)
    returns = train_off_policy_agent(env, agent, replay_buffer, args)

    # 将sac作为专家，采集专家数据
    expert_states, expert_actions = sample_expert_data(agent, env, args.sample_episodes)
    bc_agent = BehaviorCloning(state_dim, action_dim, args.hidden_dim, action_bound, args)

    with tqdm(total=args.bc_learn_iter) as pbar:
        for i in range(args.bc_learn_iter):
            sample_indices = np.random.randint(0, expert_states.shape[0], size=args.batch_size)
            bc_agent.learn(expert_states[sample_indices], expert_actions[sample_indices])
            if (i + 1) % 100 == 0:
                test_reward = test_agent(bc_agent, env)
                pbar.set_postfix({'test reward': test_reward})
                wandb.log({'test reward': test_reward}, step = i)
            pbar.update(1)



