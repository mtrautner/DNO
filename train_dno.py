import torch
import numpy as np
import os, sys
import importlib.util
from importlib import import_module
from timeit import default_timer
import yaml
from tqdm import tqdm
from model.dno import DNO2d
from torch.optim import Adam
from model.utilities_module import LpLoss, LpLossMasked, LppLoss, count_params, validate, dataset_with_indices
from torch.utils.data import TensorDataset, DataLoader
from scipy.integrate import trapezoid
import pdb 


def train_dno(config_yml_path):

    # read yaml
    with open(config_yml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set up parameters from config
    save_prefix = config['save_prefix'] # prefix for saving results
    data_path = config['data_path'] # where the data is stored
    N_modes = int(config['N_modes'])  # number of modes each direction
    width = int(config['width'])  # channel width
    N_train = int(config['N_train'])  # training sample size
    N_val = int(config['N_val'])  # validation sample size
    N_test = int(config['N_test'])  # test sample size
    input_data_name = config['input_data_name']  # name of the input data
    output_data_name = config['output_data_name']  # name of the output data
    shuffle = config['shuffle']  # whether to shuffle the training data when there is more data than you wish to train on
    data_is_mat = config['data_is_mat']  # whether the data is in .mat format or .npz format
    spatial_d = config['spatial_d']  # spatial dimension of the input data (e.g., 2 for 2D problems)
    assert spatial_d == 2, "This code is currently set up for 2D problems only."
    get_grid = config['get_grid']  # whether to add grid coordinates as input features
    try: 
        N_MC = int(config['N_MC'])
    except:
        N_MC = 1
    # DNO params
    DNO_layers = config['DNO_layers']
    FNO_layers = config['FNO_layers']
    Q_bias = config['Q_bias']
    domain = config.get('domain', 'Square')
    circle_radius = config.get('circle_radius', 0.5)
    circle_extent = config.get('circle_extent', 0.5)

    if data_is_mat:
        from scipy.io import loadmat

    # File I/O
    FLAG_save_model = config['FLAG_save_model']
    FLAG_save_plots = config['FLAG_save_plots']
    SAVE_AFTER = 100 # save model every SAVE_AFTER epochs

    # Resolution subsampling
    # sub_in = 2**5       # input subsample factor (power of two) from s_max_in = 4097
    # sub_out = 2**0      # output subsample factor (power of two) from s_max_out = 33

    # Training
    batch_size = config['batch_size']  # batch size for training
    epochs = config['epochs']  # number of epochs to train
    learning_rate = config['lr']  # learning rate for Adam optimizer
    weight_decay = 1e-4
    scheduler_step = 100
    scheduler_gamma = 0.5

    # Import FNO model
    d_in = config['d_in']  # input dimension (number of input channels)
    d_out = config['d_out']  # output dimension (number of output channels)

    my_model = DNO2d

    ################################################################
    #
    # load and process data
    #
    ################################################################
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device is", device)

    # File IO
    savepath = save_prefix
    os.makedirs(savepath, exist_ok=True)

    # Load training data (optionally via a preprocess module)
    bcs_all = None
    mesh_coords_np = None
    mesh_weights_np = None
    mask_inside = None
    if config.get('preprocess'):
        preprocess_spec = config['preprocess'].strip()
        if ':' in preprocess_spec:
            mod_path, func_name = preprocess_spec.rsplit(':', 1)
        else:
            mod_path, func_name = preprocess_spec.rsplit('.', 1)
        if '-' in mod_path:
            project_root = os.path.dirname(os.path.abspath(__file__))
            file_path = os.path.join(project_root, mod_path.replace('.', os.sep) + '.py')
            spec = importlib.util.spec_from_file_location("preprocess_mod", file_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        else:
            mod = import_module(mod_path)
        preprocess_fn = getattr(mod, func_name)
        n_total = N_train + N_val + N_test
        result = preprocess_fn(data_path, n=n_total)
        mesh_coords_np = None
        mesh_weights_np = None
        if len(result) == 5:
            input_all, output_all, bcs_all_np, mesh_coords_np, mesh_weights_np = result
            bcs_all = torch.tensor(bcs_all_np, dtype=torch.float32, device=device)
        elif len(result) == 4:
            # Grid data (e.g. process_data_dno_griddata): input_all, output_all, mask, bcs
            input_all, output_all, mask_inside, bcs_all_np = result
            bcs_all = torch.tensor(bcs_all_np, dtype=torch.float32, device=device)
        elif len(result) == 3:
            input_all, output_all, bcs_all_np = result
            bcs_all = torch.tensor(bcs_all_np, dtype=torch.float32, device=device)
        else:
            input_all, output_all = result
            bcs_all = None
        print("Loaded data via preprocess:", preprocess_spec)
    elif data_is_mat:
        data = loadmat(data_path)
        input_all = data[input_data_name]
        output_all = data[output_data_name]
    else:
        data = np.load(data_path, allow_pickle=True).item()
        input_all = data[input_data_name]
        output_all = data[output_data_name]


    
    if input_all.ndim == 3:  # if input is 3D, add a channel dimension
        input_all = np.expand_dims(input_all, axis=1)  # shape (N, 1, s1, s2)
        assert d_in == 1, "Input data should have one channel if d=2 and the input data has only 3 axes"

    elif input_all.ndim == 4:  # if input is already 4D, ensure it has the right shape
        assert input_all.shape[1] == d_in, "Input data should have %d channels, but has %d" % (d_in, input_all.shape[1])

    if output_all.ndim == 3:
        output_all = np.expand_dims(output_all, axis=1) # shape (N, 1, s1, s2)

    elif output_all.ndim == 4:
        assert output_all.shape[1] == d_out, "Output data should have %d channels, but has %d" % (d_out, output_all.shape[1])

    
    # to torch 
    input_all = torch.tensor(input_all, dtype=torch.float32, device=device)
    output_all = torch.tensor(output_all, dtype=torch.float32, device=device)

    mask_tensor = None
    if mask_inside is not None:
        mask_tensor = torch.tensor(mask_inside, dtype=torch.float32, device=device)

    N_max = input_all.shape[0]

    assert N_train + N_val + N_test <= N_max, "N_train + N_val + N_test must be less than or equal to the total number of samples in the dataset."


    # Separate train, validation, and test
    # Test comes from the end, validation from before test, train from the beginning
    x_train_all = input_all[:N_train, ...]  # training input data
    y_train_all  = output_all[:N_train, ...]  # training output data

    x_val = input_all[-(N_test+N_val):-N_test, ...]  # validation input data (before test)
    y_val = output_all[-(N_test+N_val):-N_test, ...]  # validation output data

    x_test = input_all[-N_test:, ...]  # test input data (from the end)
    y_test = output_all[-N_test:, ...]  # test output data

    # Optional BCs: add to model output to get solution (out = model(x, colloc_xy=colloc_xy, weights=colloc_weights) + bcs; target y is full sols)
    bcs_train_expanded = None
    bcs_val_expanded = None
    bcs_test_expanded = None
    if bcs_all is not None:
        s1, s2 = output_all.shape[-2], output_all.shape[-1]
        bcs_train_expanded = bcs_all[:N_train].view(-1, 1, 1, 1).expand(-1, 1, s1, s2)
        bcs_val = bcs_all[-(N_test+N_val):-N_test].view(-1, 1, 1, 1).expand(-1, 1, s1, s2)
        bcs_test = bcs_all[-N_test:].view(-1, 1, 1, 1).expand(-1, 1, s1, s2)
        bcs_val_expanded = bcs_val
        bcs_test_expanded = bcs_test
    

    # Training objects: use masked loss for grid data (get_grid true) so errors are only over interior
    if mask_tensor is not None:
        loss_func = LpLossMasked(mask_tensor, size_average=False, reduction=True)
        loss_vec = LpLossMasked(mask_tensor, size_average=False, reduction=False)
    else:
        loss_func = LpLoss(size_average=False, reduction=True, weights=mesh_weights_np)
        loss_vec = LpLoss(size_average=False, reduction=False, weights=mesh_weights_np)

    # Process evaluation
    if bcs_val_expanded is not None:
        val_loader = DataLoader(TensorDataset(x_val, y_val, bcs_val_expanded), batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(TensorDataset(x_test, y_test, bcs_test_expanded), batch_size=batch_size, shuffle=False)
    else:
        val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)

    # Initialize output files
    idx_shuffle_all = []
    model_dict = {}
    optimizer_dict = {}
    train_errors_all = []
    val_errors_all = []
    test_errors_all = []
    errors_test_list = []
    # Per-run final errors and training times (for N_MC runs)
    final_train_errors = []
    final_val_errors = []
    final_test_errors = []
    train_times_per_run = []

    # Begin simple MC loops
    for loop in range(N_MC):
        print('######### Beginning MC loop %d/%d' % (loop + 1, N_MC))

        # File IO
        keym = 'model' + str(loop)
        keyo = 'optimizer' + str(loop)
        
        # Shuffle
        if shuffle:
            dataset_shuffle_idx = torch.randperm(N_train)
            idx_shuffle_all.append(dataset_shuffle_idx.numpy())
            np.save(savepath + 'idx_shuffle_all.npy', np.asarray(idx_shuffle_all))

            x_train = x_train_all[dataset_shuffle_idx, ...]
            y_train = y_train_all[dataset_shuffle_idx, ...]
            bcs_train = bcs_train_expanded[dataset_shuffle_idx, ...] if bcs_train_expanded is not None else None
        else:
            x_train = x_train_all
            y_train = y_train_all
            bcs_train = bcs_train_expanded

        # Print shapes
        print("x_train shape:", x_train.shape)
        print("y_train shape:", y_train.shape)

        if bcs_train is not None:
            train_loader = DataLoader(TensorDataset(x_train, y_train, bcs_train), batch_size=batch_size, shuffle=True)
        else:
            train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
        
        ################################################################
        #
        # training
        #
        ################################################################
        s_outputspace = y_train.shape[-2:] #tuple(y_train.shape[-2:])   # same output shape as the output dataset
        
        colloc_xy = None
        colloc_weights = None
        if domain == 'Circle' and mesh_coords_np is not None and mesh_weights_np is not None:
            colloc_xy = torch.tensor(mesh_coords_np, dtype=torch.float32, device=device)
            colloc_weights = torch.tensor(mesh_weights_np, dtype=torch.float32, device=device)
        model = my_model(
            modes1=N_modes, modes2=N_modes, width=width,
            FNO_layers=FNO_layers, DNO_layers=DNO_layers,
            s_outputspace=s_outputspace, Q_bias=Q_bias, d_in=d_in,
            domain=domain, circle_radius=circle_radius, circle_extent=circle_extent,
            get_grid=get_grid,
        ).to(device)

        print(model)
        print("DNO parameter count:", count_params(model))

        optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                    step_size=scheduler_step,
                                                    gamma=scheduler_gamma)
            
        errors = torch.zeros((epochs, 3))  # [train, val, test]
        train_errors_all.append(np.zeros((epochs, 1)))
        val_errors_all.append(np.zeros((epochs, 1)))
        test_errors_all.append(np.zeros((epochs, 1)))

        t0 = default_timer()
        for ep in tqdm(range(epochs)):
            t1 = default_timer()
        
            train_loss = 0.0
            model.train()
            for batch in train_loader:
                if len(batch) == 3:
                    x, y, bcs_b = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                    out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                    loss = loss_func(out + bcs_b, y)
                else:
                    x, y = batch[0].to(device), batch[1].to(device)
                    out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                    loss = loss_func(out, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                
            model.eval()
            val_loss = 0.0
            test_loss = 0.0

            with torch.no_grad():
                # Compute validation error (out = model(x, colloc_xy=colloc_xy, weights=colloc_weights) + bcs, compare to y)
                for batch in val_loader:
                    if len(batch) == 3:
                        x, y, bcs_b = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                        out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                        val_loss += loss_func(out + bcs_b, y).item()
                    
                    else:
                        x, y = batch[0].to(device), batch[1].to(device)
                        out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                        val_loss += loss_func(out, y).item()
            
                # Compute test error (out = model(x, colloc_xy=colloc_xy, weights=colloc_weights) + bcs, compare to y)
                for batch in test_loader:
                    if len(batch) == 3:
                        x, y, bcs_b = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                        out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                        test_loss += loss_func(out + bcs_b, y).item()
                    else:
                        x, y = batch[0].to(device), batch[1].to(device)
                        out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                        test_loss += loss_func(out, y).item()

            train_loss /= N_train
            val_loss /= N_val
            test_loss /= N_test
       
            scheduler.step()
        
            train_errors_all[loop][ep, 0] = train_loss
            val_errors_all[loop][ep, 0] = val_loss
            test_errors_all[loop][ep, 0] = test_loss
            errors[ep, 0] = train_loss
            errors[ep, 1] = val_loss
            errors[ep, 2] = test_loss

            if FLAG_save_model:
                if ep % SAVE_AFTER == 0:
                    model_dict.update({keym: model.state_dict()})
                    optimizer_dict.update({keyo: optimizer.state_dict()})
                    torch.save(model_dict, savepath + 'model_dict'  + '.pt')
                    torch.save(optimizer_dict, savepath + 'optimizer_dict' + '.pt')
        
            t2 = default_timer()
            
            print("Epoch: %d / %d, Time to train one epoch (sec): %f" % (ep+1, epochs, t2-t1))
            print("^Train L2:", train_loss, "Val L2:", val_loss, "Test L2:", test_loss)
    
            np.save(savepath + 'train_errors_all.npy', np.asarray(train_errors_all))
            np.save(savepath + 'val_errors_all.npy', np.asarray(val_errors_all))
            np.save(savepath + 'test_errors_all.npy', np.asarray(test_errors_all))
        
        # End training loop
        t_train_end = default_timer()
        train_times_per_run.append((t_train_end - t0) / 60.0)
        model_dict.update({keym: model.state_dict()})
        optimizer_dict.update({keyo: optimizer.state_dict()})
        torch.save(model_dict, savepath + 'model_dict' + '.pt')
        torch.save(optimizer_dict, savepath + 'optimizer_dict' + '.pt')
        print("Total time elapsed (min):", (t_train_end - t0) / 60.0, "Total epochs trained:", epochs)
        
        ################################################################
        #
        # evaluation
        #
        ################################################################    
        # Evaluate validation set
    
        model.eval()
        t1 = default_timer()
        er_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    x, y, bcs_b = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                    out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                    er_val_loss += loss_func(out + bcs_b, y).item()
                else:
                    x, y = batch[0].to(device), batch[1].to(device)
                    out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                    er_val_loss += loss_func(out, y).item()
        
        # Validation error
        er_val_loss /= N_val

        t2 = default_timer()
        print("Time to evaluate", N_val, "validation samples (sec):", t2-t1)
        print("Average relative L2 validation:", er_val_loss)
        
        # Evaluate test set
        t1 = default_timer()
        er_test_loss = 0.0
        state_out = torch.zeros(y_test.shape)
        errors_test = torch.zeros(y_test.shape[0])
        with torch.no_grad():
            for idx_test, batch in enumerate(test_loader):
                if len(batch) == 3:
                    x, y, bcs_b = batch[0].to(device), batch[1].to(device), batch[2].to(device)
                    out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                    er_test_loss += loss_func(out + bcs_b, y).item()
                 
                    errors_test[batch_size*idx_test:batch_size*(idx_test+1)] = loss_vec(out + bcs_b, y).cpu()
                else:
                    x, y = batch[0].to(device), batch[1].to(device)
                    out = model(x, colloc_xy=colloc_xy, weights=colloc_weights)
                    er_test_loss += loss_func(out, y).item()
                    errors_test[batch_size*idx_test:batch_size*(idx_test+1)] = loss_vec(out, y).cpu()
                state_out[batch_size*idx_test:batch_size*(idx_test+1), ...] = out.cpu()
        
        # Test error
        er_test_loss /= N_test

        t2 = default_timer()
        print("Time to evaluate", N_test, "test samples (sec):", t2-t1)
        print("Average relative L2 test:", er_test_loss)
        # Store this run's final errors for later averaging
        final_train_errors.append(float(train_errors_all[loop][-1, 0]))
        final_val_errors.append(float(er_val_loss))
        final_test_errors.append(float(er_test_loss))
        # Save test errors
        errors_test_list.append(errors_test.numpy())
        np.savez(savepath + 'test_errors_all' + '.npz',
                bochner_loss=np.asarray(test_errors_all),
                rel_test_error_list=np.asarray(errors_test_list)
                )
        
    print('######### End of all', N_MC, 'MC loops\n')

    # Write final_errors.yaml once with averages over N_MC runs and per-run training times
    with open(savepath + 'final_errors.yaml', 'w') as f:
        yaml.dump({
            'Average relative L2 train': final_train_errors,
            'Average relative L2 validation': final_val_errors,
            'Average relative L2 test': final_test_errors,
            'Training time per run (min)': train_times_per_run,
            'Model parameters': count_params(model),
        }, f)

    ################################################################
    #
    # plotting last MC trial
    #
    ################################################################
    if FLAG_save_plots:
            from util import plt, mpl
            from mpl_toolkits.axes_grid1 import ImageGrid

            plt.rcParams['figure.figsize'] = [6.0, 4.0]
            plt.rcParams['font.size'] = 16
            plt.rcParams['figure.dpi'] = 250
            plt.rcParams['savefig.dpi'] = 250
            
            plot_folder = savepath + "figures/"
            os.makedirs(plot_folder, exist_ok=True)
            
            # Plot train, validation, and test errors
            plt.close()
            plt.semilogy(errors[...,:3])
            plt.grid(True, which="both")
            plt.xlim(0, epochs)
            plt.xlabel(r'Epoch')
            plt.ylabel(r'Error')
            plt.legend(["Train", "Val", "Test"])
            plt.savefig(plot_folder + "epochs" + ".pdf", format='pdf')
            
            plt.close()

            # Begin five errors plots (out = model(x, colloc_xy=colloc_xy, weights=colloc_weights) + bcs; y_test is already full sols)
            if bcs_test_expanded is not None:
                state_out_sols = state_out + bcs_test_expanded.cpu()
                y_test_sols = y_test.cpu()
            else:
                state_out_sols = state_out
                y_test_sols = y_test.cpu()
            idx_worst = torch.argmax(errors_test).item()
            idx_Q3 = torch.argsort(errors_test)[errors_test.shape[0]*3//4].item()
            idx_median = torch.argsort(errors_test)[errors_test.shape[0]//2].item()
            idx_Q1 = torch.argsort(errors_test)[errors_test.shape[0]//4].item()
            idx_best = torch.argmin(errors_test).item()
            idxs = [idx_worst, idx_Q3, idx_median, idx_Q1, idx_best]
            np.save(savepath + 'idx_min_Q1_med_Q3_max.npy', np.array(idxs))
            names = ["worst", "3rd quartile", "median", "1st quartile", "best"]
            # Only produce 2D contour plots when output is a 2D grid (not mesh-point data)
            spatial_2d = y_test.shape[-2] > 1 and y_test.shape[-1] > 1
            if spatial_2d:
                XX = torch.linspace(0, 1, y_test.shape[-1], device='cpu')
                (YY, XX) = torch.meshgrid(XX, XX, indexing='ij')
            for i, idx in enumerate(idxs):
                input_testsort = x_test[idx,...].squeeze().cpu()
                true_testsort = y_test_sols[idx,...].squeeze()
                plot_testsort = state_out_sols[idx,...].squeeze()

                # L2 norm for normalization: support 1D mesh-point data and 2D grids
                f2 = true_testsort.squeeze() ** 2
                if f2.dim() == 1:
                    n_pt = f2.shape[0]
                    l2_true = torch.trapz(f2, dx=1.0 / max(n_pt - 1, 1), dim=0).clamp(min=1e-12) ** 0.5
                else:
                    s1, s2 = f2.shape[-2], f2.shape[-1]
                    if s1 == 1:
                        l2_true = torch.trapz(f2, dx=1.0 / max(s2 - 1, 1), axis=-1).clamp(min=1e-12) ** 0.5
                    elif s2 == 1:
                        l2_true = torch.trapz(f2, dx=1.0 / max(s1 - 1, 1), axis=-2).clamp(min=1e-12) ** 0.5
                    else:
                        l2_true = torch.trapz(torch.trapz(f2, dx=1.0 / (s2 - 1), axis=-1), dx=1.0 / (s1 - 1), axis=-1).clamp(min=1e-12) ** 0.5
                er_testsort = torch.abs(plot_testsort - true_testsort).squeeze() / l2_true

                if not spatial_2d:
                    continue  # skip contour plots for mesh-point data
                plt.close()
                fig = plt.figure(figsize=(15, 15))

                # Top row: 1x2 grid with shared colorbar
                grid_top = ImageGrid(fig, (2,1,1),  # subplot2grid style: (nrows, ncols, index)
                                    nrows_ncols=(1, 2),
                                    axes_pad=1.5,
                                    aspect=True,
                                    label_mode="L",
                                    cbar_location="right",
                                    cbar_mode="single",  # Single colorbar for top row
                                    cbar_size="7%",
                                    cbar_pad=0.2
                                    )

                # Calculate shared vmin/vmax for top two plots
                vmax = max(torch.max(plot_testsort), torch.max(true_testsort)).item()
                vmin = min(torch.min(plot_testsort), torch.min(true_testsort)).item()

                # Plot 0: FNO Output (top left)
                ax0 = grid_top[0].contourf(XX, YY, plot_testsort, vmin=vmin, vmax=vmax, cmap=mpl.cm.viridis)
                grid_top[0].set_title('DNO Output', fontsize=16)
                grid_top[0].set_xlabel(r'$x_1$')
                grid_top[0].set_ylabel(r'$x_2$')

                # Plot 1: True Final State (top right)
                ax1 = grid_top[1].contourf(XX, YY, true_testsort, vmin=vmin, vmax=vmax, cmap=mpl.cm.viridis)
                grid_top[1].set_title('True Final State', fontsize=16)
                grid_top[1].set_xlabel(r'$x_1$')
                grid_top[1].set_ylabel(r'$x_2$')

                # Shared colorbar for top row
                cb_top = grid_top[1].cax.colorbar(ax1)
                cb_top.set_label(r'State')

                # Bottom row: 1x2 grid with individual colorbars
                grid_bottom = ImageGrid(fig, (2,1,2),
                                    nrows_ncols=(1, 2),
                                    axes_pad=1.5,
                                    aspect=True,
                                    label_mode="L",
                                    cbar_location="right",
                                    cbar_mode="each",  # Individual colorbars
                                    cbar_size="7%",
                                    cbar_pad=0.2
                                    )

                # Plot 2: Input State (bottom left)
                ax2 = grid_bottom[0].contourf(XX, YY, input_testsort.squeeze(), cmap=mpl.cm.viridis)
                grid_bottom[0].set_title('Input State', fontsize=16)
                grid_bottom[0].set_xlabel(r'$x_1$')
                grid_bottom[0].set_ylabel(r'$x_2$')
                cb2 = grid_bottom[0].cax.colorbar(ax2)
                cb2.set_label(r'Input State')

                # Plot 3: Error (bottom right)
                ax3 = grid_bottom[1].imshow(er_testsort, origin="lower", interpolation="spline16",
                                        extent=(0,1,0,1), cmap=mpl.cm.viridis)
                grid_bottom[1].set_title('Normalized Pointwise Error', fontsize=16)
                grid_bottom[1].set_xlabel(r'$x_1$')
                grid_bottom[1].set_ylabel(r'$x_2$')
                cb3 = grid_bottom[1].cax.colorbar(ax3)
                cb3.set_label(r'Error')
                # Save min, median, max error plots (contour)
                plt.savefig(plot_folder + "eval_" + names[i] + ".pdf", format='pdf')
            
            # Close open figure if running interactively
            plt.close()
                

# main
if __name__ == '__main__':
    config_path = sys.argv[1] 
    train_dno(config_path)