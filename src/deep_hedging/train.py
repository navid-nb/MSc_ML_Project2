import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.deep_hedging.environment import HedgingEnv
from src.deep_hedging.generator import DeepHedgeDataset


def train_deep_agent(
    regime_df: pd.DataFrame,
    price_history: pd.DataFrame,
    regime_stats: pd.DataFrame,
    total_timesteps: int = 100_000,
    strike_moneyness: float = 0.95,
):
    print(f"\n{'='*60}\nINITIALIZING DEEP HEDGING AGENT (PPO)\n{'='*60}")

    # 1. Generate Training Data
    generator = DeepHedgeDataset(regime_df, price_history, regime_stats)

    print("Generating Training Episodes...")
    train_data = generator.generate(
        n_episodes=10000, days=21, strike_moneyness=strike_moneyness
    )

    print("Generating Validation Episodes...")
    val_data = generator.generate(
        n_episodes=2000, days=21, strike_moneyness=strike_moneyness
    )

    # 2. Create Environments
    def make_train_env():
        env = HedgingEnv(train_data, cost_bps=0.01)
        return Monitor(env)

    def make_val_env():
        env = HedgingEnv(val_data, cost_bps=0.01)
        return Monitor(env)

    train_env = DummyVecEnv([make_train_env])
    val_env = DummyVecEnv([make_val_env])

    # 3. Define Policy
    policy_kwargs = dict(
        activation_fn=torch.nn.ReLU, net_arch=dict(pi=[64, 64], vf=[64, 64])
    )

    # 4. Initialize PPO
    model = PPO(
        "MlpPolicy",
        train_env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        learning_rate=3e-4,
        gamma=1.0,
        ent_coef=0.01,
    )

    # 5. Train
    print(f"\nStarting Training for {total_timesteps} timesteps...")

    eval_callback = EvalCallback(
        val_env,
        best_model_save_path="./logs/",
        log_path="./logs/",
        eval_freq=10000,
        deterministic=True,
        render=False,
    )

    model.learn(total_timesteps=total_timesteps, callback=eval_callback)

    print("Training Complete.")
    return model
