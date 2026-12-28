import numpy as np
def detect_channel_swap(arr1: np.ndarray, arr2: np.ndarray) -> str:
    """
    Compares two of 3D numpy image arrays if they are same or swapped.
    
    Args:
        arr1 (np.ndarray): 3D numpy image array with the shape of (H, W, C) C -> 3
        arr2 (np.ndarray): 3D numpy image array with the shape of (H, W, C) C -> 3

    Returns:
        str: "same", "swapped", "unknown"
    """

    if(arr1.ndim != 3 or arr2.ndim != 3):
        raise ValueError("Arrays should be 3 dimension (H, W, C)")
    if(arr1.shape[2] != 3 or arr2.shape[2] != 3):
        raise ValueError("Arrays should have 3 color channel.")
    if(arr1.shape != arr2.shape):
        raise ValueError("Arrays must have the same shape.")

    arr1 = arr1.astype(np.float64)
    arr2 = arr2.astype(np.float64)

    diff_same = np.abs(arr1 - arr2).mean()
    diff_swapped = np.abs(arr1 - arr2[..., ::-1]).mean()

    smaller = min(diff_same, diff_swapped)
    larger = max(diff_same, diff_swapped)

    if smaller >= 0.5 * larger: # If the difference is too close it cannot be decided whether the arrays are same or swapped.
        return "unknown"
    elif(diff_same < diff_swapped):
        return "same"
    else:
        return "swapped"

    