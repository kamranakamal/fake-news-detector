import pandas as pd
import numpy as np
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from utils.helper import save_obj




vectorizer = TfidfVectorizer(
                max_features=30000,
                ngram_range=(1,2),
                sublinear_tf = True
            )



def merge_data(real_news_data_path="./data/True.csv", fake_news_data_path="./data/Fake.csv", merged_df_path="./data/combined.csv"):
    try:
        fake_news_df = pd.read_csv(fake_news_data_path)
        real_news_df = pd.read_csv(real_news_data_path)
        fake_news_df['target'] = 1
        real_news_df['target'] = 0
        pd.concat([real_news_df, fake_news_df], ignore_index=True).to_csv(merged_df_path, index=False)
    except FileNotFoundError:
        print("Wrong path make sure to enter correct path")


def transform_data(text_processor, path='./data/combined.csv', test_size=0.2):
    df = pd.read_csv(path, index_col=0)
    df = df.sample(frac=1, random_state=42).reset_index()
    df.drop_duplicates(inplace=True)
    df.drop(['date', 'subject', 'title'], axis=1, inplace=True)
    df['text'] = df['text'].apply(text_processor)
    X = df["text"]
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y)
    X_train_vec =vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    save_obj(vectorizer, './artifacts/vectorizer.pkl')
    return X_train_vec, X_test_vec, y_train, y_test


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(
        r"getty images|featured image|image|video|watch|read more|said",
        " ",
        text
    )
    text = re.sub(
    r"twitter com|pic twitter|pic|reuter",
    " ",
    text
    )
    text = re.sub(r"\s+", " ", text).strip()



    return text


    


