import pathlib


def get_project_root():
    """
    Finds the project root directory by searching for a list of file keys.
    """
    current_dir = pathlib.Path(__file__).resolve().parent

    for parent in current_dir.parents:
        if (
            (parent / "requirements.txt").exists()
            and (parent / "README.md").exists()
            and (parent / "main.ipynb").exists()
        ):
            return parent

    return current_dir
