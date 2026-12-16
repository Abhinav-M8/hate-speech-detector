from flask import render_template, Flask, request, jsonify
import pickle
import re
from nltk.corpus import stopwords
from flask_cors import CORS
'''
import subprocess
# Get the list of installed libraries
installed_packages = subprocess.check_output(['pip', 'list']).decode('utf-8')
print(installed_packages)'''

stopword = set(stopwords.words('english'))
model=pickle.load(open('model.pkl','rb'))
vectorizer=pickle.load(open('vec_file.pkl','rb'))

app = Flask(__name__)
CORS(app)
def after_cleaning(t):
    t = str(t).lower()
    t = re.sub('[^a-z\\s]', '', t)
    t = ' '.join([word for word in t.split() if word not in stopword])
    return t

@app.route('/')
def hello_world():
    return render_template('index.html')

@app.route('/api',methods=['POST'])
def api():
    data=request.get_json()
    t1= data.get('input')
    vector = vectorizer.transform([after_cleaning(t1)])
    prediction = model.predict(vector)
    if prediction[0] == 2:
        return jsonify({'response':"Not hate speech."})
    elif prediction[0] == 1:
        return jsonify({'response':"offensive language."})
    elif prediction[0] == 0:
        return jsonify({'response':"hate speech."})
    else:
        return jsonify({'response':"enter proper sentence."})

if __name__ == '__main__':
    app.run(debug=True)

