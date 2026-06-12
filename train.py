import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib
import os
import re
from scipy.sparse import hstack
import tldextract

def extract_domain_features(domain):
    if not domain:
        return {
            'domain_length': 0,
            'subdomain_count': 0,
            'hyphen_count': 0,
            'digit_count': 0
        }

    extracted = tldextract.extract(str(domain))
    main_domain = f"{extracted.domain}.{extracted.suffix}"

    return {
        'domain_length': len(main_domain),
        'subdomain_count': len(extracted.subdomain.split('.')) if extracted.subdomain else 0,
        'hyphen_count': main_domain.count('-'),
        'digit_count': sum(c.isdigit() for c in main_domain)
    }

def extract_additional_features(df):
    """Extract additional engineered features from the email data"""

    df['email_length'] = df['email_text'].apply(len)
    df['subject_length'] = df['subject'].apply(len)

    df['link_density'] = df['links_count'] / (df['email_length'] + 1)

    df['domain_age'] = df['sender_domain'].apply(lambda x: hash(x) % 30)

    df['special_chars'] = df['email_text'].apply(
        lambda x: len(re.findall(r'[!$%^&*()_+|~=`{}\[\]:";\'<>?,./]', x))
    )

    df['html_tags'] = df['email_text'].apply(
        lambda x: len(re.findall(r'<[^>]+>', x.lower()))
    )

    domain_features = df['sender_domain'].apply(extract_domain_features)

    df['domain_length'] = domain_features.apply(lambda x: x['domain_length'])
    df['subdomain_count'] = domain_features.apply(lambda x: x['subdomain_count'])
    df['hyphen_count'] = domain_features.apply(lambda x: x['hyphen_count'])
    df['digit_count'] = domain_features.apply(lambda x: x['digit_count'])
    df['url_count'] = df['email_text'].apply(
        lambda x: len(
            re.findall(
                r'https?://[^\s<>"\']+|www\.[^\s<>"\']+',
                str(x)
            )
        )
    )
    return df

def train_and_save_model():
    
    df = pd.read_csv('dataset.csv')
    
    
    df['label'] = df['label'].apply(lambda x: 1 if x == 'phishing' else 0)
    
    
    df = extract_additional_features(df)
    
    # Split data into features and target
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Preprocessing pipeline
    text_transformer = Pipeline([
        ('hashing', HashingVectorizer(n_features=2**16, alternate_sign=False,
                                     stop_words='english', ngram_range=(1, 2))),
    ])
    
    categorical_transformer = Pipeline([
        ('hash', HashingVectorizer(n_features=100, alternate_sign=False))
    ])

    numeric_features = [
        'has_attachment',
        'links_count',
        'urgent_keywords',
        'email_length',
        'subject_length',
        'link_density',
        'domain_age',
        'special_chars',
        'html_tags',
        'domain_length',
        'subdomain_count',
        'hyphen_count',
        'digit_count',
        'url_count'
    ]
    
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ('email_text', text_transformer, 'email_text'),
            ('subject', text_transformer, 'subject'),
            ('sender_domain', categorical_transformer, 'sender_domain'),
            ('num', numeric_transformer, numeric_features)
        ])
    
    
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            subsample=0.8,
            max_features='sqrt'
        ))
    ])
    
    model.fit(X_train, y_train)
    
   
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"Model accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['legitimate', 'phishing']))
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/phishing_detection_model.pkl', compress=3)
    print("Model saved as 'models/phishing_detection_model.pkl'")

if __name__ == '__main__':
    train_and_save_model()