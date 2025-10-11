# Google Reviews Analyzer
Demo: https://ryan-musgrove-reviews-analyzer.streamlit.app

<img width="1917" height="928" alt="image" src="https://github.com/user-attachments/assets/5e35a250-2669-4e82-8c63-a9c5a39caa82" />

## Overview
I built this app so I could experiment with anomaly detection and incorporate my Python coding coupled with API integration to build an interactive app that enables others to try this out as well without the user needing to understand how to code/set up a virtual environment. 
This app is built to pull the latest 100 reviews from a user inputted business and analyze the reviews to determine the probability of them being anomalous/fake by using a combination of machine learning and weighted heuristic rules.

## Features
The key features of this app are the **heuristics** (notated below) and their corresponding weight (effectiveness) as well as an **unsupervised isolation forest** machine learning model to identify outliers.

* **Short-Text Score** (Shorter texts display higher probability of being anomalous)
* **Inverse (Word) Diversity** (Less words display higher probability of being anomalous)
* **Superlative** (Higher superlative word density display higher probability of being anomalous)
* **Exclamation** (Higher exclamation point density display higher probability of being anomalous)
* **ALL-CAPS** (Higher capital letter density display higher probability of being anomalous)
* **Text Sentiment** ↔ Rating Mismatch (Overall word sentiment vs reviewer star rating - Bigger gaps display higher probability of being anomalous)
* **Duplicate Text** (Reused phrases from the dictionaries across reviews display higher probability of being anomalous)
* **Reviewer Activity** (Low total user reviews display higher probability of being anomalous)

### Adjustable Features
- **Adjustable weight sliders**: Adjust heuristic weights and anomaly threshold from the sidebar.
- **Contamination Input**: Configure the isolation forest contamination (assumed anomaly rate).
- **Double flag table**: Highlights reviews that are **both** high heuristic **and** isolation forest outliers.
- **Custom dictionaries**: Edit superlative/positive/negative words & phrases and re-analyze instantly.

## Limitations
The tool is currently limited to only pulling 100 reviews in due to API restrictions and only having the ability to analyze english reviews based on the pre-set dictionaries of phrases/words to identify reviewer sentiment. 

## Technologies Used
Python, Scikit-learn, Streamlit, Pandas, Requests, RapidAPI
