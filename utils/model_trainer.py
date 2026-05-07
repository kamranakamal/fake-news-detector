import joblib
from sklearn.svm import LinearSVC
from helper import eval_fn
from data_preprocessor import transform_data, clean_text
from helper import save_obj

model = LinearSVC()


def train_and_eval(X_train, y_train, X_test=None, y_test=None):
    model.fit(X_train, y_train)

    if X_test is not None and y_test is not None:
        y_pred_svc = model.predict(X_test)
        acc, recall, precision, f1 = eval_fn(y_pred_svc, y_test) # type: ignore
        save_obj(model, "./artifacts/model.pkl")
        return {"Accuracy":acc, 
                "recall score":recall,
                "Precision score":precision, 
                "f1 score":f1}
    elif X_test is not None:
        return model.predict(X_test)
    

X_train, X_test, y_train, y_test = transform_data(clean_text)
results = train_and_eval(X_train, y_train, X_test, y_test)
print(results)


    
