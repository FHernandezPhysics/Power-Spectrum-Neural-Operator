import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import datetime
import fno_model
from fno_model import model, x_tr, y_tr, x_va, y_va

log_path = f"training_log.txt" # Open a log file to write training progress
open(log_path, 'w').close()  # Clear the log file

# Records start time
start = datetime.datetime.now()
msg = f"Start time: {start}"
with open(log_path, 'a') as f:
                f.write(msg + '\n')

# Defines the training loop for the model
def training_loop(model, optimizer, loss, x_tr, y_tr, x_va, y_va, n_epochs, log_no, batch_size):
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    tr_hist, va_hist = [], []
    best_va = best_tr = float('inf')
    btr = bva = ""

    for epoch in range(n_epochs):
        model.train()
        running = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            l = loss(model(xb), yb)
            l.backward()
            optimizer.step()
            running += l.item() * xb.size(0)
        train_loss = running / len(x_tr)

        model.eval()
        with torch.no_grad():
            valid_loss = loss(model(x_va), y_va).item()

        # Records training and validation loss history
        tr_hist.append(train_loss)
        va_hist.append(valid_loss)

        # Print if epoch mod10 = 0 or if train/val loss pb and on final epoch
        print_bool = (epoch % log_no == 0 
                      or train_loss < best_tr 
                      or valid_loss < best_va
                      or epoch == n_epochs - 1)

        # Saves best training loss
        if train_loss < best_tr:
            best_tr = train_loss
            btr = f"Best Training Loss: {best_tr:.6f} at epoch {epoch}"

        # Saves best validation loss and model state
        if valid_loss < best_va:
            best_va = valid_loss
            bva = f"Best Validation Loss: {best_va:.6f} at epoch {epoch}"
            torch.save(model.state_dict(), 'fno_model.pth')

        # Print training progress to log file
        if print_bool:
            now = datetime.datetime.now()
            msg = f"Epoch {epoch}: {now}: Train Loss = {train_loss:.6f}, Valid Loss = {valid_loss:.6f}"

    return tr_hist, va_hist, btr, bva, msg # Outputs metrics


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
