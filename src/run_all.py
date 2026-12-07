# runs the whole project in order: prepare -> eda -> model
# run:  python src/run_all.py

import prepare_data
import eda
import model

if __name__ == "__main__":
    print("=== 1. preparing data ===")
    prepare_data.main()
    print("\n=== 2. eda ===")
    eda.main()
    print("\n=== 3. model ===")
    model.main()
