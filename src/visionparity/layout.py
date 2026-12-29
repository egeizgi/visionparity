import numpy as np

def detect_layout(arr: np.ndarray) -> str:
    """
    Checks whether the input array is in the shape of HWC, CHW or unknown.

    Args:
        arr (np.ndarray): 3D numpy image array 

    Returns:
        str: HWC, CHW, unknown
    """
    if(arr.ndim != 3):
        raise ValueError("Array should have 3 dimensions.")

    is_first_channel = arr.shape[0] == 3
    is_last_channel = arr.shape[2] == 3

    if(is_first_channel == is_last_channel):
        return "unknown"
    elif(is_first_channel):
        return "CHW"
    else:
        return "HWC"