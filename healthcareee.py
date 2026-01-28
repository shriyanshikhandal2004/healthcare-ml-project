import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

# In[2]:


df = pd.read_csv('C:/Users/BIT/Downloads/archive (3).zip')


# In[3]:


df


#  data cleaning
# 

# In[4]:


from sklearn.preprocessing import LabelEncoder


# In[5]:


from sklearn.preprocessing import StandardScaler


# In[6]:


gen_ec = LabelEncoder()
df['Gender']=gen_ec.fit_transform(df['Gender'])


# In[7]:


adm_ec = LabelEncoder()
df['Admission Type']=adm_ec.fit_transform(df['Admission Type'])


# In[8]:


tr_ec = LabelEncoder()
df['Test Results']=tr_ec.fit_transform(df['Test Results'])


# In[9]:


med_ec = LabelEncoder()
df['Medication']=med_ec.fit_transform(df['Medication'])


# In[10]:


mc_ec = LabelEncoder()
df['Medical Condition']=mc_ec.fit_transform(df['Medical Condition'])


# In[11]:


df.head(5)


# In[12]:


from sklearn.model_selection import train_test_split


# In[13]:


X = df.drop('Medication', axis=1)
y = df['Medication']
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state =142)



# In[36]:


import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer



drop_cols = [
     'Name', 'Blood Type',
    'Date of Admission', 'Doctor',
    'Insurance Provider', 'Discharge Date'
]
X_train = X_train.drop(columns=['Hospital'], errors='ignore')
X_test  = X_test.drop(columns=['Hospital'], errors='ignore')


X_train = X_train.drop(columns=drop_cols)
X_test = X_test.drop(columns=drop_cols)

# Separate numeric and non-numeric columns
numeric_cols = X_train.select_dtypes(include=['number']).columns
non_numeric_cols = X_train.select_dtypes(exclude=['number']).columns

# Apply StandardScaler only to numeric columns
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])

X_test_scaled = X_test.copy()
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

print(X_train.dtypes)

knn = KNeighborsClassifier()
knn.fit(X_train, y_train)


# In[15]:


print(X_train.dtypes)


# In[16]:





# In[17]:


X_train


# In[18]:


bt_ec = LabelEncoder()
df['Blood Type']=bt_ec.fit_transform(df['Blood Type'])


# In[19]:


from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(handle_unknown='ignore')



# In[20]:





# In[21]:





# In[22]:





# In[23]:





# In[24]:





# In[25]:


X_train


# In[26]:


from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier()

knn.fit(X_train,y_train)


# In[27]:


from sklearn.metrics import accuracy_score,  classification_report,confusion_matrix
from sklearn.model_selection import KFold
kfold = KFold(n_splits=10)
y_pred= knn.predict(X_train)
print("accuracy_score:", accuracy_score(y_train,y_pred))
print("train data accuracy",knn.score(X_train,y_train))
print( "confusion_matrix:",confusion_matrix(y_train,y_pred))
print( "classification_report:",classification_report(y_train,y_pred))


# In[28]:


y_pred


# In[29]:


import seaborn as sns
sns.heatmap(confusion_matrix(y_train,y_pred),annot=True,fmt='d')
plt.show()


# In[30]:


import numpy as np
feature_names = X_train.columns
new_patient = pd.DataFrame(
    [[73, 0, 0, 27421.341234, 303, 2, 1]],
    columns=X_train.columns
)

new_patient[new_patient.columns] = scaler.transform(new_patient)
prediction = knn.predict(new_patient)
print(prediction)

input_df = pd.DataFrame(new_patient, columns=feature_names)
new_patient_scaled = scaler.transform(input_df)



print("Predicted Medication Class:", prediction[0])
med_name = med_ec.inverse_transform([prediction[0]])
print("Predicted Medication:", med_name[0])


print(np.unique(y, return_counts=True))




# In[38]:


import os
import joblib
joblib.dump(X_train.columns.tolist(), "artifacts/features.joblib")

os.makedirs("artifacts", exist_ok=True)

joblib.dump(knn, "artifacts/model.joblib")
joblib.dump(scaler, "artifacts/scaler.joblib")
joblib.dump(imputer, "artifacts/imputer.joblib")


# In[39]:


from pydantic import BaseModel
class patient(BaseModel):
    age: int
    bmi: float
    blood_presuure: float
    
import joblib
import numpy as np

model = joblib.load("artifacts/model.joblib")
scaler = joblib.load("artifacts/scaler.joblib")
import pandas as pd

features_list = joblib.load("artifacts/features.joblib")

def predict_proba(features: dict):
    x = pd.DataFrame([features])
    x = x[features_list]              # enforce correct order
    x[numeric_cols] = scaler.transform(x[numeric_cols])
    return float(model.predict_proba(x)[0, 1])


from fastapi import FastAPI
from app.schemas import Patient


app = FastAPI()
@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/predict")
def predict(patient: Patient):
    prob = predict_proba(patient.dict())
    return {"probability": prob, "risk": "high" if prob>0.5 else "low"}
    


# In[ ]:
                                                                                                                                                                                                                                                                                                                    