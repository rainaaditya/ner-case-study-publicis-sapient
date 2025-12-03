                        
                        Named Entity Recognition (NER) – Case Study (Publicis Sapient)
                                            ADITYA RAINA

This repository contains my end-to-end submission for the NER Case Study assigned by Publicis Sapient.
The project demonstrates data preprocessing, feature engineering, model experimentation, CRF-based model training, API deployment using FastAPI, unit testing using pytest, and exploratory validation through Jupyter Notebook.

                                         Project Structure
```
ner_case_study/
│── api/
│   └── app.py
│
│── data/
│   ├── ner_dataset.csv
│   ├── splits.pkl
│   ├── baseline.pkl
│   └── crf_model.pkl
│
│── src/
│   ├── preprocess.py
│   ├── dataset.py
│   ├── train_baseline.py
│   ├── train_crf.py
│   └── predict.py
│
│── tests/
│   ├── test_api.py
│   └── test_dataset.py
│
│── NER_CaseStudy.ipynb
│── System Design Document.pdf
│── requirements.txt
│── README.md
```


                                    Setup Instructions
                                
* Create Virtual Environment
python -m venv .venv
source .venv/Scripts/activate   # Windows

* Install Dependencies
pip install -r requirements.txt

* Train the CRF Model 
python src/train_crf.py

* Run the API Server
uvicorn api.app:app --reload

>> Open the interactive Swagger UI at:

                 http://127.0.0.1:8000/docs

Use this to test NER predictions through REST API.

* Running Unit Tests
pytest -q

* Jupyter Notebook

A notebook is included for:

>EDA
>model testing
>CRF predictions
>performance evaluation (seqeval)

command > jupyter notebook