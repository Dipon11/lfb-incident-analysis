
# models.py
"""
ML model training and evaluation.
Q1, Q2, Q3 pipelines.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from config import *
from utils import save_figure, log


class MLModels:
    """ML pipeline for all three business questions."""
    
    def __init__(self, df, output_dir='reports/'):
        self.df = df
        self.output_dir = output_dir
        self.results = {}
        self.models = {}
    
    def prepare_q1_features(self):
        """Q1: Features for pre-positioning model."""
        feature_cols = ['HourOfCall', 'NumCalls']
        
        df_encoded = pd.get_dummies(
            self.df,
            columns=['PropertyCategory', 'IncidentStationGround'],
            drop_first=False
        )
        
        encoded_cols = [c for c in df_encoded.columns
                       if c.startswith(('PropertyCategory_', 'IncidentStationGround_'))]
        feature_cols.extend(encoded_cols)
        
        X = df_encoded[feature_cols].fillna(0)
        y = self.df['MultiPump']
        
        return X, y, feature_cols, df_encoded
    
    def q1_decision_tree(self):
        """Q1: Decision Tree for multi-pump prediction."""
        log("\n" + "="*60)
        log("Q1 — DECISION TREE: Multi-Pump Prediction")
        log("="*60)
        
        X, y, feature_cols, _ = self.prepare_q1_features()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        dt = DecisionTreeClassifier(**Q1_DT_CONFIG)
        dt.fit(X_train, y_train)
        
        y_pred_train = dt.predict(X_train)
        y_pred_test = dt.predict(X_test)
        
        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred_test)
        
        log(f"Train Accuracy: {train_acc*100:.2f}%")
        log(f"Test Accuracy:  {test_acc*100:.2f}%")
        log(f"Overfitting gap: {(train_acc-test_acc)*100:.2f}%")
        log(f"\nClassification Report:")
        log(classification_report(y_test, y_pred_test,
                                  target_names=['Single Pump', 'Multi Pump']))
        
        imp = pd.Series(dt.feature_importances_, index=feature_cols).sort_values(ascending=False)
        log(f"\nTop 10 Features:")
        for feat, val in imp.head(10).items():
            log(f"  {feat:<40} {val:.4f}")
        
        self.results['q1_dt'] = {
            'model': dt,
            'accuracy': test_acc,
            'importance': imp,
        }
        self.models['q1_dt'] = dt
        
        return self
    
    def q1_logistic_regression(self):
        """Q1: Logistic Regression for multi-pump prediction."""
        log("\nQ1 — LOGISTIC REGRESSION: Multi-Pump Prediction")
        log("="*60)
        
        X, y, feature_cols, _ = self.prepare_q1_features()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)
        
        lr = LogisticRegression(**Q1_LR_CONFIG)
        lr.fit(X_train_sc, y_train)
        
        train_acc = lr.score(X_train_sc, y_train)
        test_acc = lr.score(X_test_sc, y_test)
        
        log(f"Train Accuracy: {train_acc*100:.2f}%")
        log(f"Test Accuracy:  {test_acc*100:.2f}%")
        log(f"Overfitting gap: {(train_acc-test_acc)*100:.2f}%")
        
        coefs = pd.Series(lr.coef_[0], index=feature_cols).sort_values(ascending=False)
        log(f"\nTop 5 Positive Coefficients (increase multi-pump):")
        for feat, val in coefs.head(5).items():
            log(f"  {feat:<40} {val:+.4f}")
        
        self.results['q1_lr'] = {
            'model': lr,
            'accuracy': test_acc,
            'coefficients': coefs,
        }
        self.models['q1_lr'] = lr
        
        return self
    
    def prepare_q2_features(self):
        """Q2: Features for false alarm model."""
        feature_cols = ['HourOfCall', 'NumCalls']
        
        df_encoded = pd.get_dummies(
            self.df,
            columns=['PropertyCategory', 'IncidentStationGround'],
            drop_first=False
        )
        
        encoded_cols = [c for c in df_encoded.columns
                       if c.startswith(('PropertyCategory_', 'IncidentStationGround_'))]
        feature_cols.extend(encoded_cols)
        
        X = df_encoded[feature_cols].fillna(0)
        y = self.df['IsFalseAlarm']
        
        return X, y, feature_cols, df_encoded
    
    def q2_decision_tree(self):
        """Q2: Decision Tree for false alarm prediction."""
        log("\n" + "="*60)
        log("Q2 — DECISION TREE: False Alarm Prediction")
        log("="*60)
        
        X, y, feature_cols, _ = self.prepare_q2_features()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        dt = DecisionTreeClassifier(**Q2_DT_CONFIG)
        dt.fit(X_train, y_train)
        
        y_pred_train = dt.predict(X_train)
        y_pred_test = dt.predict(X_test)
        
        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred_test)
        
        log(f"Train Accuracy: {train_acc*100:.2f}%")
        log(f"Test Accuracy:  {test_acc*100:.2f}%")
        
        self.results['q2_dt'] = {
            'model': dt,
            'accuracy': test_acc,
        }
        self.models['q2_dt'] = dt
        
        return self
    
    def q2_logistic_regression(self):
        """Q2: Logistic Regression for false alarm prediction."""
        log("\nQ2 — LOGISTIC REGRESSION: False Alarm Prediction")
        log("="*60)
        
        X, y, feature_cols, _ = self.prepare_q2_features()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)
        
        lr = LogisticRegression(**Q2_LR_CONFIG)
        lr.fit(X_train_sc, y_train)
        
        train_acc = lr.score(X_train_sc, y_train)
        test_acc = lr.score(X_test_sc, y_test)
        
        log(f"Train Accuracy: {train_acc*100:.2f}%")
        log(f"Test Accuracy:  {test_acc*100:.2f}%")
        
        self.results['q2_lr'] = {
            'model': lr,
            'accuracy': test_acc,
        }
        self.models['q2_lr'] = lr
        
        return self
    
    def q3_kmeans_clustering(self):
        """Q3: K-Means for temporal-spatial hotspots."""
        log("\n" + "="*60)
        log("Q3 — K-MEANS CLUSTERING: Temporal-Spatial Hotspots")
        log("="*60)
        
        cluster_cols = [
            'HourOfCall', 'DayOfWeek', 'NumCalls',
            'ResponseTime_mins', 'MultiPump', 'IsFalseAlarm'
        ]
        cluster_cols = [c for c in cluster_cols if c in self.df.columns]
        
        df_cluster = self.df[cluster_cols].fillna(0)
        
        mms = MinMaxScaler()
        X_cluster = mms.fit_transform(df_cluster)
        
        kmeans = KMeans(**Q3_KMEANS_CONFIG)
        self.df['Cluster'] = kmeans.fit_predict(X_cluster)
        
        log(f"\nCluster Distribution (k={Q3_OPTIMAL_K}):")
        for cid, count in self.df['Cluster'].value_counts().sort_index().items():
            pct = count / len(self.df) * 100
            log(f"  Cluster {cid}: {count:,} ({pct:.1f}%)")
        
        cluster_stats = self.df.groupby('Cluster')[cluster_cols].mean().round(2)
        log(f"\nCluster Means:")
        log(cluster_stats.to_string())
        
        self.results['q3_kmeans'] = {
            'model': kmeans,
            'clusters': self.df['Cluster'].values,
            'stats': cluster_stats
        }
        self.models['q3_kmeans'] = kmeans
        
        return self
    
    def summary(self):
        """Print model summary."""
        log(f"\n{'='*60}")
        log(f"MODEL TRAINING COMPLETE")
        log(f"{'='*60}")
        log(f"Models trained: {list(self.models.keys())}")
        return self
