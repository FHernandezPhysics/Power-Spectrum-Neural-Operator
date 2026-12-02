import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

hpc = False
if hpc:
    path = "/gpfs/scratch/ferhernandez/cosmo"

else:
    path = "/home/fhsci/cosmo"
train_loops = np.load(f'{path}/training_data/results_combined_train.npy') # shape [10000,210,8]
valid_loops = np.load(f'{path}/training_data/results_valid.npy') # shapes [1000,210,8]
test_loops = np.load(f'{path}/training_data/results_test.npy')

good_va = (valid_loops[:, :, 1] != 0).any(axis=1)
valid_loops = valid_loops[good_va]

# Pulls relevant data and converts to torch tensors
# each has shape [10000,1,210]
k_col = torch.from_numpy(train_loops[:,:,0]).to(device)
x_tr = torch.from_numpy(train_loops[:,:,1]).to(device).unsqueeze(1).float() # Training data
y_tr = torch.from_numpy(train_loops[:,:,4]).to(device).unsqueeze(1).float()
y_tr = y_tr / x_tr # Normalizes the output by the input

# each has shape [1000,1,210]
x_va = torch.from_numpy(valid_loops[:,:,1]).to(device).unsqueeze(1).float() # Validation data
y_va = torch.from_numpy(valid_loops[:,:,4]).to(device).unsqueeze(1).float()
y_va = y_va / x_va # Normalizes the output by the input

x_te = torch.from_numpy(test_loops[:,:,1]).to(device).unsqueeze(1).float() # Test data
y_te = torch.from_numpy(test_loops[:,:,4]).to(device).unsqueeze(1).float()

# Normalization
# Divide to make smaller
y_tr /= x_tr
y_va /= x_va
y_te /= x_te

x_str = x_tr.abs().median() # what we normaalize x by
x_sva = x_va.abs().median()
x_ste = x_te.abs().median()

x_tr /= x_str
x_va /= x_sva
x_te /= x_ste

# Inverse hyperbolic sine
x_tr = torch.asinh(x_tr)
x_va = torch.asinh(x_va)
x_te = torch.asinh(x_te)

y_tr = torch.asinh(y_tr)
y_va = torch.asinh(y_va)
y_te = torch.asinh(y_te)

# max/min normalization
x_max = np.array([x_tr.max(), x_va.max(), x_te.max()])
x_min = np.array([x_tr.min(), x_va.min(), x_te.min()])

y_max = np.array([y_tr.max(), y_va.max(), y_te.max()])
y_min = np.array([y_tr.min(), y_va.min(), y_te.min()])

x_tr = (x_tr - x_min[0]) / (x_max[0] - x_min[0])
x_va = (x_va - x_min[1]) / (x_max[1] - x_min[1])
x_te = (x_te - x_min[2]) / (x_max[2] - x_min[2])

y_tr = (y_tr - y_min[0]) / (y_max[0] - y_min[0])
y_va = (y_va - y_min[1]) / (y_max[1] - y_min[1])
y_te = (y_te - y_min[2]) / (y_max[2] - y_min[2])

# Defines the Fourier layers for the FNO
class FourierLayer(nn.Module):
    def __init__(self, in_features, out_features, modes):
        super(FourierLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1) # linear weight matrix
        self.kernel = nn.Parameter((1 / (in_features * out_features)) *
                                   torch.randn(in_features, out_features, modes,
                                                dtype=torch.cfloat)) # kernel matrix for fourier component

    def forward(self, x):
        batch_size, _, signal_length = x.shape
        x_ft = torch.fft.rfft(x, dim=-1) # take fft of input
        Rft = torch.einsum('bin,ion->bon', x_ft[:, :, :self.modes], self.kernel) # multiply input by the kernel
        x_if = torch.fft.irfft(Rft, n=signal_length, dim=-1) # take inverse fft to get fourier output
        Wx = torch.einsum('oi,bin->bon', self.weight, x) # multiply input by weight to get linear output
        return torch.nn.functional.silu(Wx + x_if) # add linear and fourier outputs and apply silu

width,modes = 32, 16

# Defines the FNO model
model = nn.Sequential(
    nn.Conv1d(1, width, 1), # input layer, does lifting
    FourierLayer(width, width, modes), # fourier layer
    FourierLayer(width, width, modes), # fourier layer
    FourierLayer(width, width, modes), # fourier layer
    FourierLayer(width, width, modes), # fourier layer
    nn.Conv1d(width, 128, 1), # linear layer
    nn.SiLU(),
    nn.Conv1d(128, 1, 1) # output layer
).to(device)

# undoes normalization
def denorm(z, zmin, zmax):
    return np.sinh(z.astype(np.float64) * (zmax - zmin) + zmin)

log_path = "test_log.txt" # Open a log file to write training progress
open(log_path, 'w').close()  # Clear the log file

model.load_state_dict(torch.load('nt_model.pth'))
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

xmin_te, xmax_te = (np.asarray(a, dtype=np.float64)[2] for a in (x_min, x_max))
ymin_te, ymax_te = (np.asarray(a, dtype=np.float64)[2] for a in (y_min, y_max))

x_phys  = denorm(x_np,  xmin_te, xmax_te) * float(x_ste)   # raw x
yt_phys = denorm(yt_np, ymin_te, ymax_te) * x_phys         # raw y (undo y/x)
yp_phys = denorm(yp_np, ymin_te, ymax_te) * x_phys
k_np = k_col.detach().cpu().numpy() if torch.is_tensor(k_col) else np.asarray(k_col)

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
