from stable_baselines3.common.results_plotter import load_results
import matplotlib.pyplot as plt

log_dir = "C:\\Users\\Yashas H D\\Desktop\\PYTHON\\shanthesh\\logs\\PPO_1"

df = load_results(log_dir)

plt.figure(figsize=(8, 5))
plt.plot(df["timesteps"], df["r"].rolling(50).mean())
plt.title("Episode Reward (50-episode Moving Average)")
plt.xlabel("Timesteps")
plt.ylabel("Reward")
plt.grid(True)
plt.tight_layout()
plt.show()
