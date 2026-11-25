import numpy as np

train_cosmo_params = np.load('data/cosmo_params_combined_train.npy')
train_spectra      = np.load('data/pk_lin_combined_train.npy')[:,0,:]

valid_cosmo_params = np.load('data/cosmo_params_valid.npy')
valid_spectra      = np.load('data/pk_lin_valid.npy')[:,0,:]

test_cosmo_params = np.load('data/cosmo_params_test.npy')
test_spectra      = np.load('data/pk_lin_test.npy')[:,0,:]

k = np.logspace(-5,2,210)

names=['As_1e9','ns','H0','omegab','omegam','w0','wa']

# These come from EE2:
parameter_bounds = np.array([
    [1.7, 2.5],    # As_1e9
    [0.92, 1.0],   # n_s
    [61, 73],      # H_0
    [0.04, 0.06],  # Omega_b
    [0.24,0.40],   # Omega_m
    [-1.3, -0.7],  # w_0
    [-0.7,0.7],    # w_a
])

train_parameter_bounds = np.copy(parameter_bounds)

fracs = 0.05*(parameter_bounds[:,1] - parameter_bounds[:,0])
train_parameter_bounds[:,0] -= fracs
train_parameter_bounds[:,1] += fracs

ranges = {}
ranges_train = {}
for i,n in enumerate(names):
    ranges[n] = parameter_bounds[i]
    ranges_train[n] = train_parameter_bounds[i]
    
train_loops = np.load('data/results_combined_train.npy')
valid_loops = np.load('data/results_valid.npy')
test_loops = np.load('data/results_test.npy')

print(train_loops.shape)
print(valid_loops.shape)
print(test_loops.shape)
