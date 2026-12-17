# Used Car Price Prediction

**Autor:** Andreiana George

Proiect complet de machine learning pentru estimarea prețului unei mașini second-hand în USD.

## Rezultatul principal

Am comparat patru modele pe același split 80/20:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | **$1,070.31** | **$2,436.00** | **0.9000** |
| HistGradientBoosting | $1,140.15 | $2,462.16 | 0.8978 |
| Ridge | $1,275.44 | $2,897.98 | 0.8585 |
| Decision Tree | $1,293.68 | $2,767.91 | 0.8709 |

Modelul final este **Random Forest Regressor**.

MAE ≈ 1.070 USD înseamnă că, în medie, estimarea diferă de prețul real cu aproximativ 1.070 USD pe setul de test.

Pentru exemplul Volkswagen Golf 2014 din cerință, modelul evaluat estimează aproximativ **$12,566**.

## Structura proiectului

```text
car-price-prediction/
├── data/
│   ├── cars.csv
│   └── cars_clean_with_features.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── src/
│   ├── config.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── model_comparison.py
├── models/
│   └── car_price_model.joblib
├── reports/
│   ├── model_comparison.csv
│   ├── prediction_examples.csv
│   └── assignment_example_prediction.csv
├── predict_price.py
├── requirements.txt
├── README.md
└── SUBMISSION.txt
```

## Dataset

Dataset inițial:
- 56.244 rânduri;
- 12 coloane;
- target: `priceUSD`.

Valori lipsă identificate:
- `volume(cm3)`: 47;
- `drive_unit`: 1.905;
- `segment`: 5.291.

Prețurile sunt foarte asimetrice:
- mediană: aproximativ 5.350 USD;
- maxim brut: 235.235 USD.

## Curățarea datelor

Am:
- normalizat numele coloanelor;
- standardizat valorile categorice la lowercase;
- păstrat valorile lipsă care pot fi tratate în pipeline;
- eliminat doar extreme evident problematice:
  - priceUSD în afara 100–100.000;
  - year în afara 1950–2020;
  - mileage peste 1.500.000 km;
  - volume(cm3) în afara 500–8.000, cu excepția valorilor lipsă.

După curățare rămân aproximativ **55.863** rânduri.

## Feature engineering

Am creat:
- `car_age`;
- `mileage_per_year`;
- `engine_volume_liters`;
- `is_newer_car`;
- `is_high_mileage`.

Pentru `car_age` folosesc anul de referință **2020**, deoarece cele mai noi mașini din dataset sunt din 2019. Astfel, caracteristicile rămân coerente cu perioada reprezentată de date.

## Preprocesare

Numerice:
- `SimpleImputer(strategy="median")`.

Categorice:
- `SimpleImputer(strategy="most_frequent")`;
- `OrdinalEncoder` pentru modelele bazate pe arbori;
- `OneHotEncoder` pentru baseline-ul Ridge.

Pentru target aplic `log1p` prin `TransformedTargetRegressor`, deoarece distribuția prețului este puternic asimetrică.

## Instalare

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Apoi:

```bash
pip install -r requirements.txt
```

## Curățarea datelor

```bash
python src/data_cleaning.py
```

## Compararea modelelor

```bash
python src/model_comparison.py
```

## Antrenarea modelului final

```bash
python src/model_training.py
```

Modelul este salvat în:

```text
models/car_price_model.joblib
```

## Evaluare

```bash
python src/model_evaluation.py
```

## Predicție interactivă

```bash
python predict_price.py
```

Exemplul din cerință:

```text
make: volkswagen
model: golf
year: 2014
condition: with mileage
mileage(kilometers): 180000
fuel_type: diesel
volume(cm3): 1600
color: black
transmission: mechanics
drive_unit: front-wheel drive
segment: C
```

Estimarea obținută în validarea proiectului este de aproximativ:

```text
$12,566
```

## Notebook

Notebook-ul:

```text
notebooks/01_eda_and_modeling.ipynb
```

conține:
- EDA;
- valori lipsă și extreme;
- distribuția targetului;
- feature engineering;
- preprocesare;
- compararea a 4 modele;
- MAE, MSE, RMSE și R²;
- tabel preț real / estimat / eroare;
- concluzia asupra modelului final.

## De ce Random Forest?

Am ales Random Forest pentru că are cel mai mic MAE și cel mai bun R² dintre modelele comparate, fără să fie mult mai greu de explicat sau utilizat.

În această problemă acord prioritate MAE deoarece este ușor de comunicat: modelul greșește în medie cu aproximativ 1.070 USD.


## Reproductibilitatea modelului salvat

Fișierul `models/car_price_model.joblib` conține exact modelul Random Forest
antrenat pe setul de train (80%) și evaluat pe setul de test (20%).
Am păstrat această versiune pentru ca predicțiile modelului salvat să corespundă
cu metricile și exemplele raportate în notebook. După alegerea modelului,
într-un proiect de producție acesta ar putea fi reantrenat pe toate datele,
dar predicțiile s-ar putea modifica ușor.

## Limitări

- Modelul învață din piața reprezentată de acest dataset, nu din prețurile globale actuale.
- Nu include echipări opționale, istoricul accidentelor sau locația.
- Pentru mărci/modele complet noi, encoderul tratează categoriile necunoscute cu valoarea -1.
- Prețurile foarte rare sau foarte scumpe sunt mai greu de estimat.

## Idei pentru o versiune viitoare

- tuning cu RandomizedSearchCV;
- CatBoost/XGBoost;
- intervale de încredere;
- API REST;
- monitorizarea drift-ului;
- actualizarea periodică cu date noi;
- interpretare SHAP.

## Publicare pe GitHub

Creează un repository public, de exemplu:

```text
car-price-prediction
```

Apoi:

```bash
git init
git add .
git commit -m "Initial used-car price regression project"
git branch -M main
git remote add origin https://github.com/USERNAME/car-price-prediction.git
git push -u origin main
```
