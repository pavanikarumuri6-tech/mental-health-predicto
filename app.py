from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import os

app = Flask(__name__)

# --- 1. డేటాను లోడ్ చేసి శుద్ధి చేయడం ---
df = pd.read_csv('MentalDisorder.csv')
df.columns = df.columns.str.strip() # కాలమ్ నేమ్స్ పక్కన స్పేస్ ఉంటే తీసేస్తుంది
df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

# --- 2. కేటగిరీలను నంబర్లలోకి మార్చడం (Encoding) ---
ordinal_map = {'Seldom': 0, 'Sometimes': 1, 'Usually': 2, 'Most-Often': 3}
for col in ['Sadness', 'Euphoric', 'Exhausted', 'Sleep dissorder']:
    df[col] = df[col].map(ordinal_map)

binary_cols = ['Mood Swing', 'Suicidal thoughts', 'Anorxia', 'Authority Respect', 'Try-Explanation', 
               'Aggressive Response', 'Ignore & Move-On', 'Nervous Break-down', 'Admit Mistakes', 'Overthinking']
df[binary_cols] = df[binary_cols].replace({'YES': 1, 'NO': 0})

le = LabelEncoder()
df['Type of Disorder'] = le.fit_transform(df['Type of Disorder'])

# --- 3. మోడల్ ట్రైనింగ్ ---
X = df.drop(['Patient Number', 'Type of Disorder'], axis=1)
y = df['Type of Disorder']
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # HTML ఫామ్ నుండి డేటాను తీసుకోవడం
    # ఇక్కడ form_keys అనేవి మీ index.html లోని 'name' ట్యాగ్స్ తో సమానంగా ఉండాలి
    form_keys = ['sadness', 'euphoric', 'exhausted', 'sleep', 'mood', 'suicidal', 
                 'anorxia', 'respect', 'explanation', 'aggressive', 'ignore', 
                 'nervous', 'mistakes', 'overthinking']
    
    try:
        input_features = [int(request.form[key]) for key in form_keys]
        prediction = model.predict([input_features])
        result = le.inverse_transform(prediction)[0]
        return render_template('index.html', prediction_text=f'Analysis Result: {result}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    # వెబ్ హోస్టింగ్ కోసం పోర్ట్ సెట్టింగ్
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)