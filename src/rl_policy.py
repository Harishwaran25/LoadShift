"""TensorFlow DQN maintenance policy (replace vs monitor).

Uses a small Keras Q-network with experience replay over MaintenanceEnv.
Supports ablations: no threshold warm-start, no RMS floor interlock.
"""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.maintenance_env import (
    ACTION_MONITOR,
    ACTION_REPLACE,
    CostModel,
    MaintenanceEnv,
    run_policy,
)


def _build_qnet(obs_dim: int, n_actions: int = 2, hidden: int = 64):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(obs_dim,), dtype=tf.float32)
    x = tf.keras.layers.Dense(hidden, activation="relu")(inputs)
    x = tf.keras.layers.Dense(hidden, activation="relu")(x)
    outputs = tf.keras.layers.Dense(n_actions, activation=None)(x)
    model = tf.keras.Model(inputs, outputs)
    return model


class ReplayBuffer:
    def __init__(self, capacity: int = 20_000):
        self.buf: deque = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            np.asarray(s, dtype=np.float32),
            np.asarray(a, dtype=np.int32),
            np.asarray(r, dtype=np.float32),
            np.asarray(s2, dtype=np.float32),
            np.asarray(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    """Epsilon-greedy DQN over MaintenanceEnv observations."""

    def __init__(
        self,
        obs_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 3000,
    ):
        import tensorflow as tf

        self.obs_dim = obs_dim
        self.n_actions = 2
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self._step = 0
        self.q = _build_qnet(obs_dim)
        self.q_target = _build_qnet(obs_dim)
        self.q_target.set_weights(self.q.get_weights())
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
        self.loss_fn = tf.keras.losses.Huber()
        self.buffer = ReplayBuffer()

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore and random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        import tensorflow as tf

        q = self.q(np.asarray(obs, dtype=np.float32)[None, :], training=False)
        return int(tf.argmax(q, axis=1).numpy()[0])

    def remember(self, s, a, r, s2, done):
        self.buffer.push(s, a, r, s2, done)

    def decay_epsilon(self):
        self._step += 1
        frac = min(1.0, self._step / max(1, self.epsilon_decay_steps))
        self.epsilon = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def train_step(self, batch_size: int = 64) -> float | None:
        if len(self.buffer) < batch_size:
            return None
        import tensorflow as tf

        s, a, r, s2, d = self.buffer.sample(batch_size)
        next_q = self.q_target(s2, training=False)
        max_next = tf.reduce_max(next_q, axis=1)
        target = r + self.gamma * max_next * (1.0 - d)
        with tf.GradientTape() as tape:
            q = self.q(s, training=True)
            idx = tf.stack([tf.range(batch_size), a], axis=1)
            q_a = tf.gather_nd(q, idx)
            loss = self.loss_fn(target, q_a)
        grads = tape.gradient(loss, self.q.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.q.trainable_variables))
        return float(loss.numpy())

    def update_target(self):
        self.q_target.set_weights(self.q.get_weights())

    def save(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.q.save(path / "qnet.keras")
        meta = {
            "obs_dim": self.obs_dim,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> "DQNAgent":
        import tensorflow as tf

        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        agent = cls(obs_dim=int(meta["obs_dim"]))
        agent.q = tf.keras.models.load_model(path / "qnet.keras")
        agent.q_target.set_weights(agent.q.get_weights())
        agent.epsilon = float(meta.get("epsilon", 0.05))
        return agent


def make_greedy_policy(agent: DQNAgent, rms_floor: float | None = None):
    """Greedy Q-policy; optional RMS floor blocks replace while vibration is quiet."""

    def policy(obs: np.ndarray, env: MaintenanceEnv) -> int:
        action = agent.act(obs, explore=False)
        if (
            action == ACTION_REPLACE
            and rms_floor is not None
            and float(env.df["rms"].iloc[env.step_idx]) < rms_floor
        ):
            return ACTION_MONITOR
        return action

    return policy


def _seed_replay_from_threshold(
    agent: DQNAgent,
    train_dfs: list[pd.DataFrame],
    cost: CostModel,
    stop_interval_hours: float,
    include_classifier: bool,
) -> None:
    """Behavior-clone the RMS threshold policy into the replay buffer."""
    from src.threshold_policy import fit_rms_thresholds, make_threshold_policy

    failure_dfs = [
        df
        for df in train_dfs
        if ("is_failure_run" not in df.columns or bool(df["is_failure_run"].iloc[0]))
        and str(df.get("fault_label", pd.Series(["x"])).iloc[0]).lower()
        not in {"healthy", "normal", "non_failure"}
    ]
    fit_dfs = failure_dfs or train_dfs
    thr = fit_rms_thresholds(fit_dfs)
    policy = make_threshold_policy(thr)
    for df in train_dfs:
        env = MaintenanceEnv(
            df,
            cost=cost,
            stop_interval_hours=stop_interval_hours,
            include_classifier=include_classifier,
        )
        obs = env.reset()
        while True:
            # On healthy negatives, threshold may still fire — keep that as demos of cost.
            action = int(policy(obs, env)) if env.is_failure_run else ACTION_MONITOR
            next_obs, reward, done, _ = env.step(action)
            agent.remember(obs, action, reward, next_obs, float(done))
            obs = next_obs
            if done:
                break
    for _ in range(200):
        agent.train_step(batch_size=min(64, len(agent.buffer)))
    agent.update_target()


def train_on_episodes(
    train_dfs: list[pd.DataFrame],
    val_df: pd.DataFrame | None = None,
    cost: CostModel | None = None,
    stop_interval_hours: float = 72.0,
    include_classifier: bool = False,
    episodes: int = 80,
    target_update_every: int = 10,
    seed: int = 0,
    warm_start: bool = True,
    use_rms_floor: bool = True,
    healthy_dfs: list[pd.DataFrame] | None = None,
) -> tuple[DQNAgent, list[dict]]:
    """Train DQN by sampling training episodes; optionally early-stop on val cost."""
    random.seed(seed)
    np.random.seed(seed)
    cost = cost or CostModel()
    pool = list(train_dfs)
    if healthy_dfs:
        pool = pool + list(healthy_dfs)
    probe = MaintenanceEnv(
        train_dfs[0],
        cost=cost,
        stop_interval_hours=stop_interval_hours,
        include_classifier=include_classifier,
    )
    agent = DQNAgent(
        obs_dim=probe.obs_dim,
        # Keep exploration mild after warm-start so threshold cloning is not erased.
        epsilon_start=0.45 if not warm_start else 0.12,
        epsilon_decay_steps=max(1200, episodes * 20),
        epsilon_end=0.02,
    )
    if warm_start:
        _seed_replay_from_threshold(
            agent, pool, cost, stop_interval_hours, include_classifier
        )
        for _ in range(600):
            agent.train_step(batch_size=min(64, len(agent.buffer)))
        agent.update_target()

    history = []
    best_val = float("inf")
    best_weights = [w.copy() for w in agent.q.get_weights()]

    for ep in range(episodes):
        # Light mix of healthy negatives (false-replace pressure) without drowning failures.
        if healthy_dfs and random.random() < 0.12:
            df = random.choice(healthy_dfs)
        else:
            df = random.choice(train_dfs)
        n = len(df)
        if n <= 6:
            start = 0
        elif random.random() < 0.85:
            lo = max(0, int(0.55 * n))
            hi = max(lo, n - 5)
            start = random.randint(lo, hi)
        else:
            start = 0
        env = MaintenanceEnv(
            df,
            cost=cost,
            stop_interval_hours=stop_interval_hours,
            include_classifier=include_classifier,
            start_step=start,
        )
        obs = env.reset()
        ep_reward = 0.0
        while True:
            action = agent.act(obs, explore=True)
            next_obs, reward, done, _ = env.step(action)
            agent.remember(obs, action, reward, next_obs, float(done))
            agent.train_step()
            agent.decay_epsilon()
            obs = next_obs
            ep_reward += reward
            if done:
                break
        if (ep + 1) % target_update_every == 0:
            agent.update_target()

        row = {"episode": ep, "train_reward": ep_reward, "epsilon": agent.epsilon}
        if val_df is not None and (ep + 1) % 5 == 0:
            from src.threshold_policy import fit_rms_thresholds

            thr_val = fit_rms_thresholds(train_dfs)
            rms_floor = float(thr_val["rms_low"]) if use_rms_floor else None
            val_env = MaintenanceEnv(
                val_df,
                cost=cost,
                stop_interval_hours=stop_interval_hours,
                include_classifier=include_classifier,
            )
            res = run_policy(val_env, make_greedy_policy(agent, rms_floor=rms_floor))
            row["val_cost"] = res.total_cost
            row["val_caught"] = res.caught
            row["val_premature"] = res.premature
            row["val_missed"] = res.missed
            score = (
                res.total_cost
                + (15.0 if res.premature else 0.0)
                + (25.0 if res.missed else 0.0)
                - (8.0 if res.caught else 0.0)
            )
            if score < best_val:
                best_val = score
                best_weights = [w.copy() for w in agent.q.get_weights()]
        history.append(row)

    if best_weights is not None:
        agent.q.set_weights(best_weights)
        agent.update_target()
    agent.epsilon = agent.epsilon_end
    return agent, history


def evaluate_leave_one_run_rl(
    episodes: dict[str, pd.DataFrame],
    cost: CostModel | None = None,
    stop_interval_hours: float = 72.0,
    include_classifier: bool = False,
    train_episodes: int = 80,
    models_dir: Path | None = None,
    warm_start: bool = True,
    use_rms_floor: bool = True,
    healthy_episodes: dict[str, pd.DataFrame] | None = None,
    variant_name: str = "rl_default",
) -> dict:
    """Leave-one-run-out RL evaluation on failure episodes; optional healthy mix-in."""
    cost = cost or CostModel()
    ids = list(episodes.keys())
    healthy_dfs = list(healthy_episodes.values()) if healthy_episodes else None
    folds = []
    for holdout in ids:
        train_ids = [i for i in ids if i != holdout]
        val_id = train_ids[-1]
        train_dfs = [episodes[i] for i in train_ids if i != val_id]
        if not train_dfs:
            train_dfs = [episodes[i] for i in train_ids]
            val_df = episodes[holdout]
        else:
            val_df = episodes[val_id]

        from src.threshold_policy import fit_rms_thresholds

        thr = fit_rms_thresholds([episodes[i] for i in train_ids])
        agent, hist = train_on_episodes(
            train_dfs,
            val_df=val_df,
            cost=cost,
            stop_interval_hours=stop_interval_hours,
            include_classifier=include_classifier,
            episodes=train_episodes,
            warm_start=warm_start,
            use_rms_floor=use_rms_floor,
            healthy_dfs=healthy_dfs,
        )
        if models_dir is not None:
            agent.save(Path(models_dir) / f"holdout_{holdout}")

        env = MaintenanceEnv(
            episodes[holdout],
            cost=cost,
            stop_interval_hours=stop_interval_hours,
            include_classifier=include_classifier,
        )
        rms_floor = float(thr["rms_low"]) if use_rms_floor else None
        result = run_policy(env, make_greedy_policy(agent, rms_floor=rms_floor))
        folds.append(
            {
                "holdout": holdout,
                "caught": result.caught,
                "premature": result.premature,
                "missed": result.missed,
                "false_replace": result.false_replace,
                "replace_step": result.replace_step,
                "lead_time_hours": result.lead_time_hours,
                "total_cost": result.total_cost,
                "n_steps": result.n_steps,
                "train_history_tail": hist[-3:],
            }
        )

    n = len(folds)
    return {
        "policy": "dqn_tensorflow",
        "variant": variant_name,
        "warm_start": warm_start,
        "use_rms_floor": use_rms_floor,
        "include_classifier_features": include_classifier,
        "n_healthy_train": len(healthy_dfs) if healthy_dfs else 0,
        "n_folds": n,
        "catch_rate": sum(f["caught"] for f in folds) / n,
        "premature_rate": sum(f["premature"] for f in folds) / n,
        "miss_rate": sum(f["missed"] for f in folds) / n,
        "mean_cost": float(np.mean([f["total_cost"] for f in folds])),
        "mean_lead_time_hours": float(
            np.mean([f["lead_time_hours"] for f in folds if f["lead_time_hours"] is not None])
            if any(f["lead_time_hours"] is not None for f in folds)
            else np.nan
        ),
        "folds": folds,
        "cost_model": asdict(cost),
        "stop_interval_hours": stop_interval_hours,
    }
