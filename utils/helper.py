import joblib
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score


def eval_fn(y_pred, y_true):
    acc = accuracy_score(y_true,y_pred)
    rec_score = recall_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    f1 = f1_score(y_true,y_pred)
    return acc, rec_score, precision, f1

def load_model(model_path, preprocessor_path=None):
    model = joblib.load(model_path)
    if preprocessor_path:
        preprocessor = joblib.load(preprocessor_path)
        return model, preprocessor
    return model



def predict(text, model, preprocessor):
    text = preprocessor.transform([text])
    pred = model.predict(text)
    label = "fake news" if pred[0]==1 else "real news"
    return int(pred[0]), label

def save_obj(obj, path):
    joblib.dump(obj, path)





