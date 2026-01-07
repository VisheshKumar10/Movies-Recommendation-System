#!/usr/bin/env python
# coding: utf-8

# In[93]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[94]:


df=pd.read_csv("movies_metadata.csv",low_memory=False)
df.head()


# In[95]:


df.isnull().sum()


# In[96]:


df.shape
df.columns


# In[97]:


df=df[['title','genres','overview','tagline','popularity','vote_average']]


# In[98]:


df


# In[99]:


df.isnull().sum()


# In[100]:


df.duplicated().sum()


# In[101]:


df=df.drop_duplicates()


# In[102]:


df.duplicated().sum()


# In[103]:


df=df.dropna(subset=['title'])


# In[104]:


df.isnull().sum()


# In[105]:


import ast


# In[106]:


#ast.literal_eval is used to find the name in the dict skipping the other datatype
df['genres']=df['genres'].apply(lambda x:" ".join([i['name'] for i in ast.literal_eval(x)]))


# In[107]:


df['overview']=df['overview'].fillna(" ")
df['tagline']=df['tagline'].fillna(" ")


# In[108]:


df.head()


# Combine because of NLP processing 

# In[109]:


df['tags']=df['overview'] +" "+ df['genres'] +" "+ df["tagline"]


# In[110]:


df.head()


# Text Preprocessing

# In[111]:


df["tags"][0]


# In[112]:


import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re


# In[113]:


nltk.download("stopwords")
nltk.download("wordnet")


# In[114]:


Stop_words=set(stopwords.words("english"))
lemmatizer=WordNetLemmatizer()


# In[115]:


def preprocess_text(text):
    text=str(text).lower()  #lower case 
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()
  #remove stopwords
    words = [word for word in words if word not in Stop_words]

  #lemmatize
    words = [lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)


# In[124]:


df['tags']=df['tags'].apply(preprocess_text)


# In[125]:


df['tags'][1]

df = df.reset_index(drop = True)

# Vectorization using tfidf

# In[126]:


from sklearn.feature_extraction.text import TfidfVectorizer


# In[127]:


tfidf=TfidfVectorizer(max_features=50000,ngram_range=(1,2),stop_words='english')


# In[128]:


ifidf_matrix=tfidf.fit_transform(df['tags'])


# In[129]:


ifidf_matrix
# In[131]:


indices = pd.Series(df.index,index = df['title'].str.lower()).drop_duplicates()
indices


# In[132]:


from sklearn.metrics.pairwise import cosine_similarity

def recommed(title , n=10):
    title=title.lower()
    if title not in indices:
        return ["Movie is not found"]
    idx = indices[title]
    sim_score = cosine_similarity(ifidf_matrix[idx], ifidf_matrix).flatten()
    similar_idx = sim_score.argsort()[::-1][1:n+1]
    return df['title'].iloc[similar_idx].tolist()



# In[133]:


recommed('Avatar')


# In[ ]:


import pickle

pickle.dump(ifidf_matrix,open('tfidf_matrix.pkl','wb'))

pickle.dump(indices,open('indices.pkl','wb'))

df.to_pickle('df.pkl')

pickle.dump(tfidf,open('tfidf.pkl','wb'))

