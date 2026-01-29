import h5py
import numpy as np
import pdb

# Load the HDF5 file
h5_file = 'ns_incom_inhom_2d_512-100.h5'
output_file = 'ns_incom_inhom_2d_128-t500.h5'  # Output filename

'''
Data information: 
Top-level keys: ['force', 'particles', 't', 'velocity']
  Dataset: force
    Shape: (4, 512, 512, 2)
    Dtype: float32
  Dataset: particles
    Shape: (4, 1000, 512, 512, 1)
    Dtype: float32
  Dataset: t
    Shape: (4, 1000)
    Dtype: float32
  Dataset: velocity
    Shape: (4, 1000, 512, 512, 2)
    Dtype: float32

'''

print(f"Loading data from: {h5_file}")
with h5py.File(h5_file, 'r') as f_in:
    print(f"Top-level keys: {list(f_in.keys())}")
    
    # Extract force with spatial downsampling to match: [:, ::4, ::4, :]
    # This will give shape (4, 128, 128, 2)
    print("\nExtracting force subset [:, ::4, ::4, :]...")
    force_subset = f_in['force'][:, ::4, ::4, :]
    print(f"  Original shape: {f_in['force'].shape}")
    print(f"  Subset shape: {force_subset.shape}")
    
    # Extract particles subset: [:, :100, ::4, ::4, :]
    # This will give shape (4, 100, 128, 128, 1)
    print("\nExtracting particles subset [:, ::2, ::4, ::4, :]...")
    particles_subset = f_in['particles'][:, ::2, ::4, ::4, :]
    print(f"  Original shape: {f_in['particles'].shape}")
    print(f"  Subset shape: {particles_subset.shape}")
    
    print("\nExtracting t subset [:, ::2]...")
    t_subset = f_in['t'][:, ::2]
    print(f"  Original shape: {f_in['t'].shape}")
    print(f"  Subset shape: {t_subset.shape}")
    
    print("\nExtracting velocity subset [:, ::2, ::4, ::4, :]...")
    velocity_subset = f_in['velocity'][:, ::2, ::4, ::4, :]
    print(f"  Original shape: {f_in['velocity'].shape}")
    print(f"  Subset shape: {velocity_subset.shape}")


    # Save to new file
    print(f"\nSaving to: {output_file}")
    with h5py.File(output_file, 'w') as f_out:
        f_out.create_dataset('particles', data=particles_subset, dtype=particles_subset.dtype)
        f_out.create_dataset('force', data=force_subset, dtype=force_subset.dtype)
        f_out.create_dataset('t', data=t_subset, dtype=t_subset.dtype)
        f_out.create_dataset('velocity', data=velocity_subset, dtype=velocity_subset.dtype)

        print(f"\nSaved datasets: {list(f_out.keys())}")
        print("\nDataset shapes in output file:")
        for key in f_out.keys():
            print(f"  {key}: {f_out[key].shape}")


print(f"\nExtraction complete! Output saved to: {output_file}")

# Enter debugger to examine results
pdb.set_trace()
