import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import datetime
import nt_model
from nt_model import model, training_loop, x_tr, y_tr, x_va, y_va

log_path = f"training_log.txt" # Open a log file to write training progress
open(log_path, 'w').close()  # Clear the log file

# Records start time
start = datetime.datetime.now()
msg = f"Start time: {start}"
with open(log_path, 'a') as f:
                f.write(msg + '\n')
                
n_epochs = 5000
lr = 1e-3
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
loss = nn.MSELoss()
log_no = 100
batch_size = 100

# Runs the training loop and saves the training and validation loss history
tr_hist, va_hist, btr, bva, msg = training_loop(model, optimizer, loss, x_tr, y_tr, x_va, y_va, n_epochs, log_no, batch_size)
torch.save(tr_hist, 'training_results.npy')
torch.save(va_hist, 'validation_results.npy')
with open(log_path, 'a') as f:
                f.write(msg + '\n')

# Records end time and duration of training
end = datetime.datetime.now()
msg = f"End time: {end}"
dur = f"Duration: {end - start}"
with open(log_path, 'a') as f:
                f.write(msg + '\n')
                f.write(dur + '\n')
                f.write(btr + '\n') # Records best training loss
                f.write(bva + '\n') # best validation loss
