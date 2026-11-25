# PPO training speed (CPU)

Measured with `scripts/train_ppo.py --seed 42 --total-timesteps 50000` (SB3 PPO defaults, MlpPolicy, `SubprocVecEnv` + `VecMonitor`, device cpu).

- Machine: x86_64, nproc = 16, n_envs = 8
- Env steps played: 65,536 (whole rollouts of n_envs × n_steps)
- Training time (`model.learn`, incl. evaluations): 28.3 s
- Of that, evaluation on 30 val days every 20,000 steps: 0.7 s
- **Speed: 2,316 env steps/s** (whole run)

## Estimates (linear in the number of steps, same machine and n_envs, evaluation share included)

| Steps | Estimated time |
|---:|---:|
| 500,000 | 3.6 min |
| 1,000,000 | 7.2 min |
| 2,000,000 | 14.4 min |

Short runs include fixed start-up costs (subprocess start, first rollout), so long runs are usually slightly faster per step than this estimate.
