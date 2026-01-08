#!/usr/bin/env python
# coding: utf-8

# In[6]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score



# In[36]:


df=pd.read_csv("Smart_Farming_Crop_Yield_2024.csv")
df.head()


# In[37]:


df.info()


# In[38]:


df.describe()


# In[39]:


# Check missing values
df.isnull().sum()


# In[40]:


df=df.dropna()


# In[41]:


# feature extractio
X = df[['temperature_C', 'humidity_%', 'rainfall_mm', 'soil_moisture_%']]
y = df['crop_disease_status']


# In[42]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[43]:


from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])



# In[44]:


df.dtypes



# In[46]:


X = df.drop('crop_disease_status', axis=1)
y = df['crop_disease_status']




# In[47]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[48]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



# In[49]:


from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# In[50]:


from sklearn.metrics import mean_squared_error, r2_score

y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# In[ ]:




