import gradio as gr
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import joblib

# Charger les modèles et le scaler
models = {
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(criterion="entropy", max_depth=4),
    "Random Forest": RandomForestClassifier(n_estimators=30),
    "SVM": SVC(gamma='scale'),
    "Logistic Regression": LogisticRegression(max_iter=1200000),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
}

# Encodage des catégories
pmap = {'icmp': 0, 'tcp': 1, 'udp': 2}
fmap = {'SF': 0, 'S0': 1, 'REJ': 2, 'RSTR': 3, 'RSTO': 4, 'SH': 5, 'S1': 6, 'S2': 7, 'RSTOS0': 8, 'S3': 9, 'OTH': 10}
attacks_types = {
    'normal': 'normal',
    'back': 'dos', 'buffer_overflow': 'u2r', 'ftp_write': 'r2l', 'guess_passwd': 'r2l', 'imap': 'r2l',
    'ipsweep': 'probe', 'land': 'dos', 'loadmodule': 'u2r', 'multihop': 'r2l', 'neptune': 'dos', 'nmap': 'probe',
    'perl': 'u2r', 'phf': 'r2l', 'pod': 'dos', 'portsweep': 'probe', 'rootkit': 'u2r', 'satan': 'probe',
    'smurf': 'dos', 'spy': 'r2l', 'teardrop': 'dos', 'warezclient': 'r2l', 'warezmaster': 'r2l',
}

# Colonnes originales
columns = [..., 'target']  # remplace les ... par la liste complète (tu l'as déjà définie dans ton code)

# Fonction de prédiction
def predict_intrusions(file, model_choice):
    df = pd.read_csv(file, names=columns)

    # Sécuriser la transformation target → Attack Type
    df['Attack Type'] = df['target'].apply(
        lambda r: attacks_types[r.strip().rstrip('.')] if isinstance(r, str) and r.strip().rstrip('.') in attacks_types else 'unknown'
    )

    # Supprimer certaines colonnes si elles existent
    df.drop(['target', 'is_host_login', 'num_outbound_cmds', 'service'], axis=1, inplace=True, errors='ignore')

    # Encodage protocole et flag
    if 'protocol_type' in df.columns:
        df['protocol_type'] = df['protocol_type'].map(pmap)
    if 'flag' in df.columns:
        df['flag'] = df['flag'].map(fmap)

    # Supprimer colonnes fortement corrélées si elles existent
    drop_cols = [
        'num_root', 'srv_serror_rate', 'srv_rerror_rate', 'dst_host_srv_serror_rate',
        'dst_host_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate',
        'dst_host_same_srv_rate'
    ]
    df.drop(columns=[col for col in drop_cols if col in df.columns], inplace=True)

    # Séparation X/y
    y = df['Attack Type']
    X = df.drop(['Attack Type'], axis=1)

    # Mise à l’échelle
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Entraînement
    model = models[model_choice]
    model.fit(X_scaled, y)

    # Prédiction
    preds = model.predict(X_scaled)
    df['Prediction'] = preds

    return df[['Attack Type', 'Prediction']].head(10)


# Interface Gradio
interface = gr.Interface(
    fn=predict_intrusions,
    inputs=[
        gr.File(label="Fichier CSV de données KDD"),
        gr.Dropdown(choices=list(models.keys()), label="Choisir un modèle")
    ],
    outputs=gr.Dataframe(label="Prévision des types d'attaque (10 premiers)")
)

interface.launch()
