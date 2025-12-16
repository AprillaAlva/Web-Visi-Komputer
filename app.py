from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import pandas as pd
from math import log2
from pprint import pformat
from sklearn import tree
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import io
import base64
from skimage.feature import graycomatrix, graycoprops
from PIL import Image, ImageOps
from collections import Counter

app = Flask(__name__)
CORS(app)

# DATA & LOGIKA KLASIFIKASI DAUN (KNN)
DAUN_DATASET = [
    {'features': [0.12, 0.92, 0.95, 0.55], 'class': 'Jahe'},
    {'features': [0.14, 0.90, 0.94, 0.52], 'class': 'Jahe'},
    {'features': [0.13, 0.91, 0.96, 0.53], 'class': 'Jahe'},
    {'features': [0.15, 0.89, 0.93, 0.50], 'class': 'Jahe'},
    {'features': [0.12, 0.93, 0.95, 0.54], 'class': 'Jahe'},
    {'features': [0.25, 0.85, 0.88, 0.40], 'class': 'Kunyit'},
    {'features': [0.28, 0.82, 0.86, 0.38], 'class': 'Kunyit'},
    {'features': [0.26, 0.84, 0.87, 0.39], 'class': 'Kunyit'},
    {'features': [0.30, 0.80, 0.85, 0.35], 'class': 'Kunyit'},
    {'features': [0.27, 0.83, 0.87, 0.37], 'class': 'Kunyit'},
    {'features': [0.40, 0.75, 0.78, 0.25], 'class': 'Temulawak'},
    {'features': [0.43, 0.72, 0.76, 0.22], 'class': 'Temulawak'},
    {'features': [0.41, 0.74, 0.77, 0.24], 'class': 'Temulawak'},
    {'features': [0.45, 0.70, 0.75, 0.20], 'class': 'Temulawak'},
    {'features': [0.42, 0.73, 0.77, 0.23], 'class': 'Temulawak'},
]

# DATA & LOGIKA DECISION TREE (PLAY GOLF)
data_golf = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rainy', 'Rainy', 'Rainy', 'Overcast', 'Sunny',
                'Sunny', 'Rainy', 'Sunny', 'Overcast', 'Overcast', 'Rainy'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool', 'Mild',
                'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High',
                'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
    'Windy': ['False', 'False', 'True', 'False', 'False', 'True', 'True', 'False',
                'False', 'False', 'True', 'True', 'False', 'True'],
    'PlayGolf': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No',
                'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}

def entropy(target_col):
    elements, counts = np.unique(target_col, return_counts=True)
    entropy_value = 0
    for i in range(len(elements)):
        probability = counts[i] / np.sum(counts)
        entropy_value -= probability * log2(probability)
    return round(entropy_value, 3)

def info_gain(data, split_attribute_name, target_name="PlayGolf"):
    total_entropy = entropy(data[target_name])
    vals, counts = np.unique(data[split_attribute_name], return_counts=True)
    weighted_entropy = 0
    for i in range(len(vals)):
        subset = data[data[split_attribute_name] == vals[i]]
        weighted_entropy += (counts[i] / np.sum(counts)) * entropy(subset[target_name])
    return round(total_entropy - weighted_entropy, 3)

def Id3(data, originaldata, features, target_attribute_name="PlayGolf", parent_node_class=None):
    if len(np.unique(data[target_attribute_name])) <= 1:
        return np.unique(data[target_attribute_name])[0]
    elif len(data) == 0:
        return np.unique(originaldata[target_attribute_name])[np.argmax(np.unique(originaldata[target_attribute_name], return_counts=True)[1])]
    elif len(features) == 0:
        return parent_node_class
    else:
        parent_node_class = np.unique(data[target_attribute_name])[np.argmax(np.unique(data[target_attribute_name], return_counts=True)[1])]
        gains = [info_gain(data, feature, target_attribute_name) for feature in features]
        best_feature_index = np.argmax(gains)
        best_feature = features[best_feature_index]
        tree_structure = {best_feature: {}}
        remaining_features = [f for f in features if f != best_feature]
        for value in np.unique(data[best_feature]):
            sub_data = data[data[best_feature] == value]
            subtree = Id3(sub_data, data, remaining_features, target_attribute_name, parent_node_class)
            tree_structure[best_feature][value] = subtree
    return tree_structure

# RUTE HALAMAN (ROUTES)
@app.route('/')
def index_page():
    return render_template('index.html')

@app.route('/glcm')
def glcm_page():
    return render_template('glcm.html')

@app.route('/knn')
def knn_page():
    return render_template('knn.html')

@app.route('/decision_tree')
def decision_tree_page():
    df = pd.DataFrame(data_golf)
    table_html = df.to_html(classes='table table-striped table-bordered table-dark', index=False)
    return render_template('decision_tree.html', table_data=table_html)

@app.route('/naive_bayes')
def naive_bayes_page():
    return render_template('naive_bayes.html')

# API ENDPOINTS

# API 1: GLCM 
@app.route('/calculate_glcm', methods=['POST'])
def calculate_glcm():
    try:
        if 'image' not in request.files: return jsonify({'error': 'No file'}), 400
        file = request.files['image']
        angles_str = request.form.get('angles', '0, 45, 90, 135')
        angles_list_deg = [int(a.strip()) for a in angles_str.split(',') if a.strip()] or [0]
        angles_list_rad = [np.deg2rad(a) for a in angles_list_deg]
        img_original = Image.open(file.stream)
        try: img_oriented = ImageOps.exif_transpose(img_original)
        except: img_oriented = img_original
        img_grayscale = img_oriented.convert('L')
        glcm = graycomatrix(np.array(img_grayscale), distances=[1], angles=angles_list_rad, levels=256, symmetric=True, normed=True)
        features = {
            'Contrast': np.mean(graycoprops(glcm, 'contrast')),
            'Dissimilarity': np.mean(graycoprops(glcm, 'dissimilarity')),
            'Homogeneity': np.mean(graycoprops(glcm, 'homogeneity')),
            'Energy': np.mean(graycoprops(glcm, 'energy')),
            'Correlation': np.mean(graycoprops(glcm, 'correlation')),
            'ASM': np.mean(graycoprops(glcm, 'ASM'))
        }
        buffered = io.BytesIO()
        img_grayscale.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return jsonify({'features': features, 'grayscale_image': f"data:image/png;base64,{img_str}"})
    except Exception as e: return jsonify({'error': str(e)}), 500

# API 2: KNN 
@app.route('/classify_leaf', methods=['POST'])
def classify_leaf():
    try:
        data = request.json
        input_features = np.array(data['features'])
        k = int(data['k'])
        distances = []
        for item in DAUN_DATASET:
            d = np.linalg.norm(input_features - np.array(item['features']))
            distances.append((d, item['class']))
        distances.sort(key=lambda x: x[0])
        neighbors = distances[:k]
        vote_counts = Counter([item[1] for item in neighbors])
        return jsonify({'prediction': vote_counts.most_common(1)[0][0], 'k': k, 'neighbors': neighbors, 'votes': dict(vote_counts)})
    except Exception as e: return jsonify({'error': str(e)}), 500

# API 3: DECISION TREE 
@app.route('/run_decision_tree', methods=['POST'])
def run_decision_tree_endpoint():
    try:
        # 1. Cek apakah ada data custom dari frontend
        request_data = request.json
        
        if request_data and 'data' in request_data:
            # Jika ada, gunakan data tersebut
            raw_data = request_data['data']
            df = pd.DataFrame(raw_data)
        else:
            # Jika tidak ada (fallback), gunakan data default
            df = pd.DataFrame(data_golf)

        # 2. Validasi Data (Penting agar tidak error saat ID3)
        if df.empty:
            return jsonify({'status': 'error', 'message': 'Data kosong!'}), 400
            
        # 3. Manual ID3
        features = list(df.columns[:-1]) 
        tree_result = Id3(df, df, features, target_attribute_name=df.columns[-1])
        text_output = pformat(tree_result, indent=4)
        
        # 4. Sklearn Visualization
        le = LabelEncoder()
        df_encoded = df.apply(le.fit_transform)
        
        X = df_encoded.iloc[:, :-1] 
        y = df_encoded.iloc[:, -1]  
        
        if len(np.unique(y)) < 2:
            return jsonify({
                'status': 'success', 
                'text_tree': text_output, 
                'plot_image': None, 
                'message': 'Visualisasi grafik membutuhkan minimal 2 variasi target (contoh: Yes dan No).'
            })

        clf = tree.DecisionTreeClassifier(criterion='entropy').fit(X, y)
        
        plt.figure(figsize=(10, 6))
        tree.plot_tree(clf, feature_names=list(X.columns), class_names=le.classes_, filled=True, rounded=True)
        
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plt.close()
        plot_url = base64.b64encode(img.getvalue()).decode('utf8')
        
        return jsonify({
            'status': 'success', 
            'text_tree': text_output, 
            'plot_image': f"data:image/png;base64,{plot_url}"
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

# API 4: NAIVE BAYES (KASUS 1: KOMPUTER)
@app.route('/run_nb_computer', methods=['POST'])
def run_nb_computer():
    try:
        input_json = request.json
        
        # 1. Cek apakah ada dataset custom dari frontend
        if 'dataset' in input_json and len(input_json['dataset']) > 0:
            data = input_json['dataset'] # List of lists
        else:
            # Default Data
            data = [
                ["Muda", "Rendah", "Ya", "Tidak"], ["Muda", "Rendah", "Tidak", "Tidak"],
                ["Muda", "Sedang", "Tidak", "Ya"], ["Tengah", "Rendah", "Ya", "Ya"],
                ["Tengah", "Sedang", "Tidak", "Ya"], ["Tengah", "Tinggi", "Ya", "Ya"],
                ["Tua", "Sedang", "Tidak", "Tidak"], ["Tua", "Tinggi", "Tidak", "Ya"],
                ["Muda", "Tinggi", "Ya", "Ya"], ["Tua", "Rendah", "Tidak", "Tidak"],
                ["Tengah", "Tinggi", "Tidak", "Ya"], ["Muda", "Sedang", "Ya", "Ya"],
            ]
        
        # 2. Persiapan Data Latih
        X_train = [row[:-1] for row in data]
        y_train = [row[-1] for row in data]
        
        # Encode Fitur
        encoders = [LabelEncoder() for _ in range(len(X_train[0]))]
        X_encoded = np.column_stack([encoders[i].fit_transform([row[i] for row in X_train]) for i in range(len(X_train[0]))])
        
        # Encode Target
        y_encoder = LabelEncoder()
        y_encoded = y_encoder.fit_transform(y_train)
        
        # 3. Latih Model
        model = CategoricalNB()
        model.fit(X_encoded, y_encoded)
        
        # 4. Ambil Data Input Test Case
        test_case = [input_json['usia'], input_json['pendapatan'], input_json['pelajar']]
        
        # 5. Prediksi
        test_encoded = np.column_stack([encoders[i].transform([test_case[i]]) for i in range(len(test_case))])
        pred = model.predict(test_encoded)
        result = y_encoder.inverse_transform(pred)[0]
        
        # Hitung Probabilitas
        proba = model.predict_proba(test_encoded)[0]
        proba_dict = {cls: round(prob, 4) for cls, prob in zip(y_encoder.classes_, proba)}
        
        return jsonify({
            'status': 'success',
            'prediction': result,
            'probability': proba_dict
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

# API 5: NAIVE BAYES (KASUS 2: PROMO)
@app.route('/run_nb_promo', methods=['POST'])
def run_nb_promo():
    try:
        input_json = request.json
        
        # 1. Cek Dataset Custom
        if 'dataset' in input_json and len(input_json['dataset']) > 0:
            # Frontend mengirim List of Dicts, ubah ke DataFrame
            df = pd.DataFrame(input_json['dataset'])
        else:
            # Default Data
            data = {
                'Penghasilan': ['Tinggi','Sedang','Rendah','Tinggi','Sedang','Rendah','Tinggi','Sedang','Rendah','Tinggi'],
                'Pekerjaan': ['PNS','Swasta','Mahasiswa','Swasta','PNS','PNS','Mahasiswa','Swasta','Swasta','Swasta'],
                'Promo': ['Ada','Tidak','Ada','Ada','Tidak','Ada','Tidak','Ada','Tidak','Ada'], 
                'Bel!': ['Ya','Tidak','Ya','Ya','Tidak','Ya','Tidak','Ya','Tidak','Ya'] 
            }
            df = pd.DataFrame(data)
        
        test_case = {
            'Penghasilan': input_json['penghasilan'],
            'Pekerjaan': input_json['pekerjaan'],
            'Promo': input_json['promo']
        }
        
        # --- A. PERHITUNGAN MANUAL ---
        kelas = df['Bel!'].unique()
        prior = {}
        likelihood = {k: 1.0 for k in kelas}
        steps = [] 
        
        # Hitung Prior
        for k in kelas:
            count = len(df[df['Bel!'] == k])
            prior[k] = count / len(df)
            steps.append(f"P({k}) = {count}/{len(df)} = {prior[k]:.3f}")
        
        # Hitung Likelihood
        for feature in test_case.keys():
            for k in kelas:
                subset = df[df['Bel!'] == k]
                count_val = len(subset[subset[feature] == test_case[feature]])
                n_subset = len(subset)
                n_unique = len(df[feature].unique())
                
                # Laplace Smoothing
                prob = (count_val + 1) / (n_subset + n_unique)
                likelihood[k] *= prob
                
                steps.append(f"P({feature}={test_case[feature]} | {k}) = ({count_val} + 1) / ({n_subset} + {n_unique}) = {prob:.3f}")

        # Hitung Posterior
        posterior = {k: prior[k] * likelihood[k] for k in kelas}
        total_post = sum(posterior.values())
        norm_posterior = {k: v / total_post for k, v in posterior.items()}
        
        manual_result = max(norm_posterior, key=norm_posterior.get)
        
        # --- B. PERHITUNGAN SKLEARN ---
        encoders = {}
        df_encoded = df.copy()
        for col in df.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df[col])
            encoders[col] = le
            
        X = df_encoded[['Penghasilan','Pekerjaan','Promo']]
        y = df_encoded['Bel!']
        
        model = CategoricalNB()
        model.fit(X, y)
        
        test_vector = [
            encoders['Penghasilan'].transform([test_case['Penghasilan']])[0],
            encoders['Pekerjaan'].transform([test_case['Pekerjaan']])[0],
            encoders['Promo'].transform([test_case['Promo']])[0]
        ]
        
        sklearn_pred = model.predict([test_vector])[0]
        sklearn_result = encoders['Bel!'].inverse_transform([sklearn_pred])[0]
        sklearn_proba = model.predict_proba([test_vector])[0]
        sklearn_proba_dict = {cls: round(prob, 4) for cls, prob in zip(encoders['Bel!'].classes_, sklearn_proba)}

        return jsonify({
            'status': 'success',
            'manual': {
                'prediction': manual_result,
                'posterior': {k: round(v, 4) for k,v in norm_posterior.items()},
                'steps': steps
            },
            'sklearn': {
                'prediction': sklearn_result,
                'probability': sklearn_proba_dict
            }
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
    
if __name__ == '__main__':
    app.run(debug=True, port=5000)