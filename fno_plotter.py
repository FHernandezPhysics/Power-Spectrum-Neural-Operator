import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from fno_model import model, x_te, y_te, x_max, y_max, x_min, y_min

log_path = "test_log.txt" # Open a log file to write training progress
open(log_path, 'w').close()  # Clear the log file

model.load_state_dict(torch.load('fno_model.pth'))
model.eval()

with torch.no_grad():
    predictions = model(x_te)
    x_np = x_te.cpu().numpy()[:,0,:]
    yt_np = y_te.cpu().numpy()[:,0,:]
    yp_np = predictions.cpu().numpy()[:,0,:]

    diff = (predictions - y_te).flatten(1)
    ref = y_te.flatten(1)
    mse = torch.mean(diff ** 2, dim=-1)
    rel = torch.norm(diff, dim=-1) / torch.norm(ref, dim=-1)
    with open(log_path, 'a') as f:
        f.write(f"Average MSE={mse.mean().item()}, Average Relative Error={rel.mean().item()}\n")
        for i, (m,r) in enumerate(zip(mse.tolist(), rel.tolist())):
            f.write(f"Sample {i}: MSE={m}, Relative Error={r}\n")

fig, (ax, ax_r) = plt.subplots(
    2, 1, figsize=(7, 7), sharex=True,
    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05}
)
n = 20
exp_colors = plt.cm.Blues(np.linspace(0.45, 1.0, n))     # expected: blues
mod_colors = plt.cm.Oranges(np.linspace(0.45, 1.0, n))   # model: oranges

# Top panel: expected vs. model
for i in range(n):
    ax.loglog(np.abs(k_col[i]), np.abs(yt_np[i]*x_np[i]), '-', color=exp_colors[i], lw=2, label=f'Expected {i}')
    ax.loglog(np.abs(k_col[i]), np.abs(yp_np[i]*x_np[i]), '--', color=mod_colors[i], lw=1, label=f'Model {i}')
ax.grid(True, which='both', alpha=0.3)

# Bottom panel: fractional error
for i in range(n):
    ax_r.semilogx(np.abs(k_col[i]), np.abs(0.04 * (yp_np[i] - yt_np[i]) / (yt_np[i])), '-', color=exp_colors[i], lw=1, label=f'Ratio {i}')
ax_r.set_ylim(0, 0.02)
ax_r.set_xlim(1e-3, 50)
ax_r.set_xlabel('k')
ax_r.set_ylabel('|model/expected - 1|')
ax_r.grid(True, which='both', alpha=0.3)

plt.savefig('predictions_plot.png', dpi=300, bbox_inches='tight')
plt.close()
