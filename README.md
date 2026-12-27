# Sign language detection model

## Run on Windows

Use the workspace virtual environment for both dependency installation and
running the app. In PowerShell, from this folder:

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe app.py
```

In VS Code, select `C:\CODE\MachineLearning\.venv\Scripts\python.exe` as the
Python interpreter for this project. The saved model uses scikit-learn, so the
interpreter that runs `app.py` must have the requirements installed.

To use another Python installation, run the same pip command with that
installation's `python.exe`, then use that same interpreter to run `app.py`.
