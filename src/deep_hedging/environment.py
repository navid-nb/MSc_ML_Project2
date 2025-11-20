import gymnasium as gym
import numpy as np
from gymnasium import spaces


class HedgingEnv(gym.Env):
    """
    Gym Environment for Deep Hedging.
    Updated for Stable Baselines3 v2.0+ (Gymnasium API compatibility).
    """

    def __init__(self, episodes_data, cost_bps=0.01):
        super(HedgingEnv, self).__init__()

        self.data = episodes_data  # Shape (N, Days, 4)
        self.n_episodes = len(episodes_data)
        self.cost_bps = cost_bps

        # Action: Change in Hedge Ratio (-1.0 to +1.0)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation: [LogMoneyness, Vol, Time, CurrentHedge]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )

        # Initialize state variables
        self.idx = 0
        self.step_idx = 0
        self.hedge_ratio = 0.0
        self.cash = 0.0

    def reset(self, seed=None, options=None):
        """
        FIX: Accepts 'seed' and returns (observation, info) tuple.
        """
        # 1. Set Seed
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        # 2. Reset State
        self.idx = np.random.randint(0, self.n_episodes)
        self.episode = self.data[self.idx]
        self.step_idx = 0
        self.max_steps = len(self.episode) - 1

        self.hedge_ratio = 0.0
        self.cash = 0.0

        # 3. Return Tuple
        return self._get_obs(), {}

    def _get_obs(self):
        current_data = self.episode[self.step_idx]
        S_t = current_data[0]
        K = self.episode[0, 0] * 0.95

        # Safety check for log(0)
        if S_t <= 0 or K <= 0:
            log_moneyness = 0.0
        else:
            log_moneyness = np.log(S_t / K)

        vol = current_data[2]
        time = current_data[3]

        return np.array([log_moneyness, vol, time, self.hedge_ratio], dtype=np.float32)

    def step(self, action):
        """
        FIX: Returns 5 values: (obs, reward, terminated, truncated, info)
        """
        current_data = self.episode[self.step_idx]
        S_t, P_t, vol, time = current_data

        delta_h = action[0]

        # Transaction Cost
        trade_value = abs(delta_h) * P_t
        cost = trade_value * self.cost_bps

        self.cash -= delta_h * P_t + cost
        self.hedge_ratio += delta_h

        self.step_idx += 1

        # Check Termination
        terminated = self.step_idx >= self.max_steps
        truncated = False  # Standard for finite horizon episodes

        # Calculate Reward (Incremental PnL)
        if terminated:
            S_next, P_next = S_t, P_t
        else:
            next_data = self.episode[self.step_idx]
            S_next, P_next = next_data[0], next_data[1]

        stock_pnl = S_next - S_t
        put_pnl = self.hedge_ratio * (P_next - P_t)

        total_pnl = stock_pnl + put_pnl - cost

        # Reward Function: Utility = Mean - Penalty * Variance
        reward = total_pnl - 0.1 * (total_pnl**2)

        # Return 5-tuple
        return self._get_obs(), reward, terminated, truncated, {}
