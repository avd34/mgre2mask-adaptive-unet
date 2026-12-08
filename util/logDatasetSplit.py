#────────────────────────────────────────────────────────────────────────────────
# Import standard libraries and modules
#────────────────────────────────────────────────────────────────────────────────
import os
from termcolor import colored

def log_dataset_split(dataset_training,
                      dataset_validation,
                      dataset_testing,
                      log_dir: str = "./logs",
                      filename: str = "datasetSplit.log"):
    """
    Write the lists of subfolder names used for training, validation, and testing
    into a log file under `log_dir/filename`.

    Args:
        dataset_training:   Dataset object with attribute `selected_folders` (list of str).
        dataset_validation: Dataset object with attribute `selected_folders` (list of str).
        dataset_testing:    Dataset object with attribute `selected_folders` (list of str).
        log_dir (str):      Directory in which to create the log file (default "./logs").
        filename (str):     Name of the log file (default "datasetSplit.log").
    """

    #────────────────────────────────────────────────────────────────────────────────
    # Extract folder lists from the dataset objects and sort them alphabetically
    #──────────────────────────────────────────────────────────────────────────────── 
    train_folders = sorted(dataset_training.selected_folders)
    val_folders   = sorted(dataset_validation.selected_folders)
    test_folders  = sorted(dataset_testing.selected_folders)

    #────────────────────────────────────────────────────────────────────────────────
    # Ensure the log directory exists; create it if it doesn't
    #──────────────────────────────────────────────────────────────────────────────── 
    os.makedirs(log_dir, exist_ok=True)

    #────────────────────────────────────────────────────────────────────────────────
    # Construct the full path to the log file
    #──────────────────────────────────────────────────────────────────────────────── 
    log_path = os.path.join(log_dir, filename)

    
    #────────────────────────────────────────────────────────────────────────────────
    # Write the subfolder names into the log file under their respective categories
    #──────────────────────────────────────────────────────────────────────────────── 
    with open(log_path, "w") as f:
        f.write("Training folders used:\n")
        for name in train_folders:
            f.write(f"{name}\n")

        f.write("\nValidation folders used:\n")
        for name in val_folders:
            f.write(f"{name}\n")

        f.write("\nTesting folders used:\n")
        for name in test_folders:
            f.write(f"{name}\n")

    #────────────────────────────────────────────────────────────────────────────────
    # Confirmation message
    #────────────────────────────────────────────────────────────────────────────────
    print("Dataset split logged to " + colored(f"{log_path}", 'blue'))
