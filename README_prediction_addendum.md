# Developer setup and prediction scripts

## Install dependencies

```bash
pip install -r requirements.txt
```

## Run predictions

Run commands from the repository root. The input CSV must contain the original raw feature columns for the selected project.

```bash
python src/predict.py --task gridvolt --input datasets/gridvolt_input.csv --output outputs/gridvolt_predictions.csv
python src/predict.py --task payshield --input datasets/payshield_input.csv --output outputs/payshield_predictions.csv
python src/predict.py --task shopsphere --input datasets/shopsphere_input.csv --output outputs/shopsphere_predictions.csv
```

The model paths in `src/predict.py` currently point to the three `.pkl` files in the repository root. If you move the model files into a `models/` folder, update the three model path constants in that script.

**Important:** Use the same compatible scikit-learn version used to train the saved models. The script is an inference starter; test it with fresh sample input CSVs before relying on its predictions.
