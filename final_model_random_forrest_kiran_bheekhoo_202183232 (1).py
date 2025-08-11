import sys
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import numpy as np


train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")
X = train_data.iloc[:, 0:71]
y = train_data.iloc[:, 71]
X_test = test_data
model = RandomForestClassifier(n_estimators=5, max_depth=70, min_samples_split=5,
                               class_weight='balanced_subsample', max_features=0.8,
                               min_samples_leaf=4, random_state=50)
model.fit(X, y)
predictions = model.predict(X_test)
np.savetxt('predictions_kiran_bheekhoo_student_id_202183232.txt', predictions, fmt='%d')