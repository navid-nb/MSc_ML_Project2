import pathlib


def get_project_root():
    """
    Finds the project root directory by searching for a key file.
    """
    current_dir = pathlib.Path(__file__).resolve().parent

    # Walk up the tree until requirements.txt is found
    for parent in current_dir.parents:
        if (parent / "requirements.txt").exists():
            return parent

    return current_dir
