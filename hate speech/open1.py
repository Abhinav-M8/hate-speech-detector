import pickle
import re
from nltk.corpus import stopwords

with open('model.pkl', 'rb') as file:
 model= pickle.load(file)
with open('vec_file.pkl','rb') as file:
    vectorizer=pickle.load(file)

stopword = set(stopwords.words('english'))

t1 = input("Enter a speech to detect : ")

def after_cleaning(t):
 t= str(t).lower()
 t = re.sub('[^a-z\\s]', '', t)
 t = ' '.join([word for word in t.split() if word not in stopword])
 return t

vector = vectorizer.transform([after_cleaning(t1)])
prediction = model.predict(vector)

if prediction[0]==2:
    print("Model says: Not a hate speech")
elif prediction[0]==1:
    print("Model says: Offensive langauage")
elif prediction[0]==0:
    print("Model says: Hate speech")
else:
    print("Please give a proper speech string")

"""shows an err for vectorizer if u import it again becuz the old vectorizer from saved model
has been thrown away and new import was made so to prevent this save vectorizer also as pickle file and 
reopen here
"""
