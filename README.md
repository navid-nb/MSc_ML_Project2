# MATH60610A-option-strategy

## Installation
 
It is recommended to use Python3.10 since we tested on it.

Create a virtual python environment `venv` and activate it:
```bash
python -m venv .venv
.venv\Scripts\activate
```

Install requirements:
```bash
pip install -r requirements.txt
```

Run `main.ipynb`. It will detect that no prior data exists 
and will pull it from WRDS. Any subsequent run of `main.ipynb` 
will reuse the last pulled data.
