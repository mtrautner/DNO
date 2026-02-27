import torch
import numpy as np
import os, sys
import importlib.util
from importlib import import_module
from timeit import default_timer
import yaml
from tqdm import tqdm
from model.fno import FNO2d
from torch.optim import Adam
from model.utilities_module import (
    LpLoss,
    LpLossMasked,
    LppLoss,
    count_params,
    validate,
    dataset_with_indices,
    get_Lap_eigfunc_sq_proj_2d,
    get_Lap_eigfunc_circle_proj_2d,
    Lap_eigfunc_sum_sq_2d,
    Lap_eigfunc_sum_circle_2d,
)
from torch.utils.data import TensorDataset, DataLoader
from scipy.integrate import trapezoid
import pdb 

# TensorDatasetID = dataset_with_indices(TensorDataset)

def train_fno(config_yml_path):

    # read yaml
    with open(config_yml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set up parameters from config
    save_prefix = config['save_prefix'] # prefix for saving results
    data_path = config['data_path'] # where the data is stored
    N_train = int(config['N_train'])  # training sample size
    N_val = int(config['N_val'])  # validation sample size
    N_test = int(config['N_test'])  # test sample size
    FNM_layers = int(config['N_layers'])  # number of layers in FNO model
    N_modes = int(config['N_modes'])  # number of Fourier modes in FNO model
    FNM_width = int(config['width'])  # width of FNO model
    input_data_name = config['input_data_name']  # name of the input data
    output_data_name = config['output_data_name']  # name of the output data
    shuffle = config['shuffle']  # whether to shuffle the training data when there is more data than you wish to train on
    data_is_mat = config['data_is_mat']  # whether the data is in .mat format or .npz format
    spatial_d = config['spatial_d']  # spatial dimension of the input data (e.g., 2 for 2D problems)
    assert spatial_d == 2, "This code is currently set up for 2D problems only."
    try: 
        N_MC = int(config['N_MC'])
    except:
        N_MC = 1

    # Optional: project model output (and target) onto Laplacian eigenfunctions before computing error
    project = config.get('project', False)
    if project:
        print("Projecting model output and target onto Laplacian eigenfunctions before computing error")
        project_domain = config.get('domain', 'Square')
        project_modes1 = config.get('project_modes')
        project_modes2 = config.get('project_modes')
        add_bc = config.get('add_bc', True)
        print(f"Project modes: {project_modes1}, {project_modes2}")
        if project_domain == 'Circle':
            project_radius = float(config.get('circle_radius', 0.5))
            project_extent = float(config.get('circle_extent', 0.5))
        else:
            project_radius = project_extent = None
        print("Projection enabled: domain=%s, modes=(%d, %d)" % (project_domain, project_modes1, project_modes2))
    else:
        project_domain = project_modes1 = project_modes2 = None
        project_radius = project_extent = None

    if data_is_mat:
        from scipy.io import loadmat

    # File I/O
    FLAG_save_model = True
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

    my_model = FNO2d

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
    if config.get('preprocess'):
        # Preprocess: "path.to.module:function_name" or "path.to.module.function_name"
        preprocess_spec = config['preprocess'].strip()
        if ':' in preprocess_spec:
            mod_path, func_name = preprocess_spec.rsplit(':', 1)
        else:
            # Last segment is the function name, rest is module path
            mod_path, func_name = preprocess_spec.rsplit('.', 1)
        # Load by file path if module name contains hyphen (e.g. data-generation)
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
        preprocess_result = preprocess_fn(data_path, n=n_total)
        if len(preprocess_result) == 3:
            input_all, output_all, mask_inside = preprocess_result
            print("Loaded data via preprocess (with interior mask):", preprocess_spec)
        else:
            input_all, output_all = preprocess_result
            mask_inside = None
            print("Loaded data via preprocess:", preprocess_spec)
    elif data_is_mat:
        data = loadmat(data_path)
        input_all = data[input_data_name]
        output_all = data[output_data_name]
        mask_inside = None
    else:
        data = np.load(data_path, allow_pickle=True).item()
        input_all = data[input_data_name]
        output_all = data[output_data_name]
        mask_inside = None
    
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
    if mask_inside is not None:
        mask_tensor = torch.tensor(mask_inside, dtype=torch.float32, device=device)
    else:
        mask_tensor = None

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

    # Training objects: use masked loss when preprocess returned interior mask (e.g. circle)
    if mask_inside is not None:
        loss_func = LpLossMasked(mask_tensor, size_average=False, reduction=True)
        loss_vec = LpLossMasked(mask_tensor, size_average=False, reduction=False)
    else:
        loss_func = LpLoss(size_average=False, reduction=True)  # relative L^2 error (summed)
        loss_vec = LpLoss(size_average=False, reduction=False)  # relative L^2 error (not summed)

    def _project_for_loss(out, y, x):
        """If project=True, project only the model output onto Laplacian eigenfunctions, then sum back to physical space; add boundary condition (second channel of x) to out_recon at every point; y is unchanged. Loss is (out_recon, y)."""
        if not project:
            return out, y
        nx, ny = out.shape[-2], out.shape[-1]
        out_ft = (nx, ny)
        if project_domain == 'Square':
            out_coef = get_Lap_eigfunc_sq_proj_2d(out, project_modes1, project_modes2)
            out_recon = Lap_eigfunc_sum_sq_2d(out_coef, out_ft)
        elif project_domain == 'Circle':
            out_coef = get_Lap_eigfunc_circle_proj_2d(
                out, project_modes1, project_modes2,
                radius=project_radius, extent=project_extent
            )
            out_recon = Lap_eigfunc_sum_circle_2d(
                out_coef, out_ft, radius=project_radius, extent=project_extent
            )
        else:
            raise ValueError(f"Project domain must be 'Square' or 'Circle', got {project_domain!r}")
        # Add boundary condition (second channel of input) to reconstructed solution at every point
        if add_bc:
            out_recon = out_recon + x[:, 1:2, :, :]
        else:
            out_recon = out_recon
        return out_recon, y

    # Process evaluation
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
        else:
            x_train = x_train_all
            y_train = y_train_all

        # # to torch tensors
        # x_train = torch.tensor(x_train, dtype=torch.float32, device=device)
        # y_train = torch.tensor(y_train, dtype=torch.float32, device=device)

        # Print shapes
        print("x_train shape:", x_train.shape)
        print("y_train shape:", y_train.shape)

        train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
        
        ################################################################
        #
        # training
        #
        ################################################################
        s_outputspace = y_train.shape[-2:] #tuple(y_train.shape[-2:])   # same output shape as the output dataset
        
        model = my_model(modes1 = N_modes, modes2 = N_modes, width = FNM_width, n_layers = FNM_layers, s_outputspace=s_outputspace, d_in = d_in).to(device)

        print(model)
        print("FNO parameter count:", count_params(model))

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
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
        
                optimizer.zero_grad()
        
                out = model(x)
                out_eff, y_eff = _project_for_loss(out, y, x)
     
                loss = loss_func(out_eff, y_eff)
                loss.backward()
        
                optimizer.step()
        
                train_loss += loss.item()
                
            model.eval()
            val_loss = 0.0
            test_loss = 0.0

            with torch.no_grad():
                # Compute validation error
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    out = model(x)
                    out_eff, y_eff = _project_for_loss(out, y, x)
                    val_loss += loss_func(out_eff, y_eff).item()
                # Compute test error
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    out = model(x)
                    out_eff, y_eff = _project_for_loss(out, y, x)
                    test_loss += loss_func(out_eff, y_eff).item()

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
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                out_eff, y_eff = _project_for_loss(out, y, x)
                er_val_loss += loss_func(out_eff, y_eff).item()
        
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
            for idx_test, (x, y) in enumerate(test_loader):
                x, y = x.to(device), y.to(device)
                out = model(x)
                out_eff, y_eff = _project_for_loss(out, y, x)
                er_test_loss += loss_func(out_eff, y_eff).item()
                errors_test[batch_size*idx_test:batch_size*(idx_test+1)] = loss_vec(out_eff, y_eff).cpu()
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

        # Begin five errors plots
        idx_worst = torch.argmax(errors_test).item()
        idx_Q3 = torch.argsort(errors_test)[errors_test.shape[0]*3//4].item()
        idx_median = torch.argsort(errors_test)[errors_test.shape[0]//2].item()
        idx_Q1 = torch.argsort(errors_test)[errors_test.shape[0]//4].item()
        idx_best = torch.argmin(errors_test).item()
        idxs = [idx_worst, idx_Q3, idx_median, idx_Q1, idx_best]
        np.save(savepath + 'idx_min_Q1_med_Q3_max.npy', np.array(idxs))
        names = ["worst", "3rd quartile", "median", "1st quartile", "best"]
        XX = torch.linspace(0, 1, y_test.shape[-1], device='cpu')
        (YY, XX) = torch.meshgrid(XX, XX, indexing='ij')
        for i, idx in enumerate(idxs):
            input_testsort = x_test[idx,...].squeeze().cpu()
            true_testsort = y_test[idx,...].squeeze().cpu()
            plot_testsort = state_out[idx,...].squeeze()

            er_testsort = torch.abs(plot_testsort - true_testsort).squeeze() \
                / torch.trapz(torch.trapz(true_testsort.squeeze()**2, dx=1./(true_testsort.shape[-1] - 1), axis=-1), dx=1./(true_testsort.shape[-2] - 1), axis=-1)**0.5
        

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
            grid_top[0].set_title('FNO Output', fontsize=16)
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

            # Plot 2: Input State (bottom left); use first channel if multi-channel
            input_2d = input_testsort.squeeze()
            if input_2d.ndim == 3:
                input_2d = input_2d[0]
            ax2 = grid_bottom[0].contourf(XX, YY, input_2d, cmap=mpl.cm.viridis)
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
    train_fno(config_path)