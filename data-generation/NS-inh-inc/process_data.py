import h5py
import numpy as np
import pdb

# Load the HDF5 file
h5_file = 'ns_incom_inhom_2d_512-100.h5'

print(f"Opening file: {h5_file}")
with h5py.File(h5_file, 'r') as f:
    print("\n" + "="*60)
    print("HDF5 File Structure:")
    print("="*60)
    
    def print_structure(name, obj):
        """Recursively print the structure of the HDF5 file"""
        if isinstance(obj, h5py.Group):
            print(f"\nGroup: {name}")
        elif isinstance(obj, h5py.Dataset):
            print(f"  Dataset: {name}")
            print(f"    Shape: {obj.shape}")
            print(f"    Dtype: {obj.dtype}")
            if obj.size < 100:  # Only print values for small datasets
                print(f"    Values: {obj[:]}")
            else:
                print(f"    Min: {np.min(obj[:])}, Max: {np.max(obj[:])}, Mean: {np.mean(obj[:])}")
    
    # Print top-level keys
    print(f"\nTop-level keys: {list(f.keys())}")
    
    # Recursively print structure
    f.visititems(print_structure)
    
    print("\n" + "="*60)
    print("File examination complete. Entering debugger...")
    print("="*60)
    print("\nYou can now explore the file interactively.")
    print("Example commands:")
    print("  f.keys() - list top-level keys")
    print("  f['key_name'] - access a dataset/group")
    print("  f['key_name'][:] - load data into memory")
    print("  f['key_name'].shape - get shape")
    print("  f['key_name'].dtype - get data type")
    print("\nNote: The file handle 'f' is closed. Reopen it if needed:")
    print("  f = h5py.File('ns_incom_inhom_2d_512-100.h5', 'r')")
    
    # Store file reference for debugging (reopen since we're in a context manager)
    file_path = h5_file

# Reopen file for interactive debugging
print("\nReopening file for interactive exploration...")
f = h5py.File(file_path, 'r')

# Enter debugger
pdb.set_trace()
