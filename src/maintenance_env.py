"""Maintenance decision environment: replace now vs keep monitoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.health_indicators import HI_COLUMNS

ACTION_MONITOR = 0
ACTION_REPLACE = 1
ACTION_NAMES = {ACTION_MONITOR: "monitor", ACTION_REPLACE: "replace"}


@dataclass
class CostModel:
    """Industrial cost model (documented for the experiment).

    Monitor cost is intentionally tiny so long episodes do not make
    immediate replacement cheaper than waiting.

    Train shaping: ``timely_bonus`` is a learning signal (not billed as cost).
    """

    premature_replace: float = 10.0
    false_replace: float = 12.0
    missed_failure: float = 50.0
    timely_replace: float = 0.0
    monitor_step: float = 0.0005
    # Replace is "timely" if hours_to_failure <= lead_hours.
    lead_hours: float = 48.0
    # Extra reward for catching within the lead window (shaping only).
    timely_bonus: float = 12.0
    # Small bonus for surviving a healthy negative without replacing.
    survive_bonus: float = 4.0


@dataclass
class EpisodeResult:
    episode_id: str
    caught: bool
    premature: bool
    missed: bool
    false_replace: bool
    survived: bool
    replace_step: int | None
    lead_time_hours: float | None
    total_cost: float
    total_reward: float
    n_steps: int
    actions: list[int]
    is_failure_run: bool


class MaintenanceEnv:
    """
    Walk an HI episode chronologically.

    Observation: HI vector + hours_to_planned_stop (normalized) + optional extras.
    Planned stops every ``stop_interval_hours`` from episode start.

    Failure runs: miss if no replace by EOL.
    Healthy negatives (``is_failure_run=False``): any replace is a false alarm;
    reaching end without replace is success.
    """

    def __init__(
        self,
        episode_df: pd.DataFrame,
        cost: CostModel | None = None,
        stop_interval_hours: float = 72.0,
        include_classifier: bool = False,
        feature_cols: list[str] | None = None,
        start_step: int = 0,
    ):
        self.df = episode_df.reset_index(drop=True)
        self.cost = cost or CostModel()
        self.stop_interval_hours = float(stop_interval_hours)
        self.include_classifier = include_classifier
        self.start_step = int(max(0, start_step))
        cols = list(feature_cols) if feature_cols else list(HI_COLUMNS)
        if include_classifier:
            for c in ("yamnet_fault_mass", "physics_target_energy", "yamnet_confidence"):
                if c in self.df.columns and c not in cols:
                    cols.append(c)
        self.feature_cols = cols
        self.features = self.df[cols].to_numpy(dtype=np.float64)
        warm = max(5, min(50, len(self.features) // 10))
        mu = self.features[:warm].mean(axis=0)
        sig = self.features[:warm].std(axis=0)
        sig = np.where(sig < 1e-8, 1.0, sig)
        self._mu = mu
        self._sig = sig
        self.hours = self.df["hours_from_start"].to_numpy(dtype=np.float64)
        self.hours_to_failure = self.df["hours_to_failure"].to_numpy(dtype=np.float64)
        self.failure_step = int(self.df["failure_step"].iloc[0])
        self.episode_id = str(self.df["episode_id"].iloc[0])
        if "is_failure_run" in self.df.columns:
            self.is_failure_run = bool(self.df["is_failure_run"].iloc[0])
        else:
            label = str(self.df.get("fault_label", pd.Series(["unknown"])).iloc[0]).lower()
            self.is_failure_run = label not in {"healthy", "normal", "non_failure"}
        self.obs_dim = len(cols) + 1
        self.reset()

    def _hours_to_planned_stop(self, step: int) -> float:
        h = float(self.hours[step])
        k = int(np.floor(h / self.stop_interval_hours))
        next_stop = (k + 1) * self.stop_interval_hours
        if abs(h - k * self.stop_interval_hours) < 1e-9 and k > 0:
            return 0.0
        return max(0.0, next_stop - h)

    def _obs(self, step: int) -> np.ndarray:
        x = (self.features[step] - self._mu) / self._sig
        h_stop = self._hours_to_planned_stop(step) / max(self.stop_interval_hours, 1e-6)
        return np.concatenate([x, [h_stop]]).astype(np.float32)

    def reset(self, start_step: int | None = None) -> np.ndarray:
        if start_step is not None:
            self.start_step = int(max(0, start_step))
        self.step_idx = min(self.start_step, self.failure_step)
        self.done = False
        self.total_reward = 0.0
        self.total_cost = 0.0
        self.actions: list[int] = []
        self.replace_step: int | None = None
        return self._obs(self.step_idx)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if self.done:
            raise RuntimeError("Episode already done; call reset()")
        action = int(action)
        self.actions.append(action)
        ttf = float(self.hours_to_failure[self.step_idx])
        reward = 0.0
        cost = 0.0
        info: dict = {"action": ACTION_NAMES.get(action, str(action))}

        if action == ACTION_REPLACE:
            self.replace_step = self.step_idx
            self.done = True
            if not self.is_failure_run:
                # Any replace on a healthy negative is a false alarm.
                progress = self.step_idx / max(1, self.failure_step)
                early_factor = 1.0 + 2.0 * (1.0 - progress)
                cost = self.cost.false_replace * early_factor
                reward = -cost
                info["outcome"] = "false_replace"
            elif ttf > self.cost.lead_hours:
                early_factor = min(3.0, ttf / max(self.cost.lead_hours, 1e-6))
                cost = self.cost.premature_replace * early_factor
                reward = -cost
                info["outcome"] = "premature"
            else:
                cost = self.cost.timely_replace
                reward = -cost + self.cost.timely_bonus
                info["outcome"] = "timely"
            info["lead_time_hours"] = ttf
        else:
            cost = self.cost.monitor_step
            reward = -cost
            info["outcome"] = "monitor"
            if self.step_idx >= self.failure_step:
                self.done = True
                if self.is_failure_run:
                    cost += self.cost.missed_failure
                    reward -= self.cost.missed_failure
                    info["outcome"] = "missed"
                else:
                    reward += self.cost.survive_bonus
                    info["outcome"] = "survived"
            else:
                self.step_idx += 1

        self.total_reward += reward
        self.total_cost += cost
        obs = self._obs(min(self.step_idx, len(self.df) - 1))
        return obs, float(reward), self.done, info

    def result(self) -> EpisodeResult:
        premature = False
        caught = False
        missed = False
        false_replace = False
        survived = False
        lead = None
        if not self.is_failure_run:
            if self.replace_step is None:
                survived = True
            else:
                false_replace = True
                premature = True  # counts against premature rate in aggregates
                lead = float(self.hours_to_failure[self.replace_step])
        elif self.replace_step is None:
            missed = True
        else:
            lead = float(self.hours_to_failure[self.replace_step])
            if lead > self.cost.lead_hours:
                premature = True
            else:
                caught = True
        return EpisodeResult(
            episode_id=self.episode_id,
            caught=caught,
            premature=premature,
            missed=missed,
            false_replace=false_replace,
            survived=survived,
            replace_step=self.replace_step,
            lead_time_hours=lead,
            total_cost=float(self.total_cost),
            total_reward=float(self.total_reward),
            n_steps=len(self.actions),
            actions=list(self.actions),
            is_failure_run=self.is_failure_run,
        )


def run_policy(
    env: MaintenanceEnv,
    policy_fn,
) -> EpisodeResult:
    """Roll out a policy callable(obs, env) -> action until done."""
    obs = env.reset()
    while True:
        action = int(policy_fn(obs, env))
        obs, _, done, _ = env.step(action)
        if done:
            break
    return env.result()
