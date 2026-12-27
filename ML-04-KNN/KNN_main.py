from pathlib import Path
import sys


## Find the code folder even when running from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parent / "_code"))

from main import main


if __name__ == "__main__":
    ## Run data preparation, both KNN experiments, CSV exports and plots.
    main()
