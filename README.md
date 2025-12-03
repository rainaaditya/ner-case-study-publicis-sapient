                        
                        Named Entity Recognition (NER) – Case Study (Publicis Sapient)
                                            ADITYA RAINA

This repository contains my end-to-end submission for the NER Case Study assigned by Publicis Sapient.
The project demonstrates data preprocessing, feature engineering, model experimentation, CRF-based model training, API deployment using FastAPI, unit testing using pytest, and exploratory validation through Jupyter Notebook.

                                         Project Structure
ner_case_study/
│── api/
│     └── app.py                 → FastAPI service for inference
│
│── data/
│     ├── ner_dataset.csv        → Original dataset
│     ├── splits.pkl             → Train/Val/Test splits
│     ├── baseline.pkl           → Logistic Regression model
│     └── crf_model.pkl          → Improved CRF model
│
│── src/
│     ├── preprocess.py          → Data loading, grouping, splitting
│     ├── dataset.py             → Feature extraction utilities
│     ├── train_baseline.py      → Baseline LR model training
│     ├── train_crf.py           → CRF model training
│     └── predict.py             → Inference utilities for API/notebook
│
│── tests/
│     ├── test_api.py            → Unit tests for API endpoint
│     └── test_dataset.py        → Tests for feature extraction
│
│── NER_CaseStudy.ipynb          → Jupyter Notebook for end-to-end exploration
│── requirements.txt             → Python dependencies
│── System Design Document.pdf   → Architecture + workflow explanation
│── README.md                    → Documentation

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