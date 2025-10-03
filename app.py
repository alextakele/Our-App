import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
from catboost import CatBoostClassifier
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                            roc_auc_score, f1_score, precision_score, recall_score,
                            roc_curve, auc)
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import warnings
import io

# Configure page
st.set_page_config(
    page_title="AI Fraud Detection Analytics Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Suppress warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("fraud_detection.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Professional color scheme and enhanced styling
st.markdown("""
<style>
    body {
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        font-size: 2.5rem;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 1.5rem;
        font-weight: 700;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%);
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    .module-button {
        width: 100%;
        margin: 6px 0;
        padding: 12px 16px;
        border-radius: 8px;
        border: none;
        background-color: #2563eb;
        color: white;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        display: flex;
        align-items: center;
        justify-content: start;
        gap: 12px;
    }
    .module-button:hover {
        background-color: #1e40af;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .module-button:disabled {
        background-color: #94a3b8;
        cursor: not-allowed;
    }
    .metric-card {
        background-color: #f8fafc;
        padding: 1.2rem;
        border-radius: 8px;
        border-left: 5px solid #2563eb;
        margin: 10px 0;
        box-shadow: 0 2px 6px rgba(0,0,0,0.1);
    }
    .status-indicator {
        display: inline-block;
        width: 14px;
        height: 14px;
        border-radius: 50%;
        margin-right: 10px;
        border: 1px solid #e2e8f0;
    }
    .status-ready { background-color: #10b981; }
    .status-not-ready { background-color: #ef4444; }
    .status-warning { background-color: #f59e0b; }
    .sidebar-section-header {
        font-size: 1.4rem;
        color: #1e3a8a;
        font-weight: 600;
        margin: 1.2rem 0 0.6rem;
        border-bottom: 2px solid #2563eb;
        padding-bottom: 6px;
    }
    .progress-bar {
        background-color: #e2e8f0;
        border-radius: 6px;
        height: 14px;
        margin: 12px 0;
        overflow: hidden;
    }
    .progress-bar-fill {
        background-color: #10b981;
        height: 100%;
        border-radius: 6px;
        transition: width 0.4s ease;
    }
    .results-table {
        border-collapse: collapse;
        width: 100%;
        margin-top: 1rem;
        font-size: 0.95rem;
        border-radius: 8px;
        overflow: hidden;
    }
    .results-table th, .results-table td {
        border: 1px solid #e2e8f0;
        padding: 10px;
        text-align: left;
    }
    .results-table th {
        background-color: #2563eb;
        color: white;
        font-weight: 600;
    }
    .results-table tr:nth-child(even) {
        background-color: #f1f5f9;
    }
    .sidebar-logo {
        display: block;
        margin: 0 auto 1rem;
        width: 90px;
        border-radius: 50%;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .help-tooltip {
        font-size: 0.9rem;
        color: #475569;
        margin-top: 1.2rem;
        padding: 12px;
        background-color: #f8fafc;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
    }
    .export-button {
        background-color: #10b981;
        color: white;
        padding: 10px 20px;
        border-radius: 6px;
        border: none;
        transition: all 0.3s ease;
        margin-top: 12px;
        font-weight: 600;
    }
    .export-button:hover {
        background-color: #059669;
        transform: translateY(-2px);
        box-shadow: 0 3px 8px rgba(0,0,0,0.15);
    }
    .action-button {
        background-color: #2563eb;
        color: white;
        padding: 10px 20px;
        border-radius: 6px;
        border: none;
        transition: all 0.3s ease;
        margin: 10px 0;
        font-weight: 600;
        width: 100%;
    }
    .action-button:hover {
        background-color: #1e40af;
        transform: translateY(-2px);
        box-shadow: 0 3px 8px rgba(0,0,0,0.15);
    }
    .reset-button {
        background-color: #ef4444;
        color: white;
        padding: 10px 20px;
        border-radius: 6px;
        border: none;
        transition: all 0.3s ease;
        margin: 10px 0;
        font-weight: 600;
        width: 100%;
    }
    .reset-button:hover {
        background-color: #dc2626;
        transform: translateY(-2px);
        box-shadow: 0 3px 8px rgba(0,0,0,0.15);
    }
</style>
""", unsafe_allow_html=True)

# -------------------- CONFIGURATION --------------------
class Config:
    """Configuration class for directory paths and settings."""
    RESULTS_DIR = 'results'
    VISUALIZATIONS_DIR = 'visualizations'
    SHAP_PLOTS_DIR = 'shap_plots'
    FEATURE_IMPORTANCE_DIR = 'feature_importance'
    
    @classmethod
    def setup_directories(cls):
        """Create necessary directories for outputs."""
        for directory in [cls.RESULTS_DIR, cls.VISUALIZATIONS_DIR, cls.SHAP_PLOTS_DIR, cls.FEATURE_IMPORTANCE_DIR]:
            os.makedirs(directory, exist_ok=True)

# -------------------- INFERENCE MODULE --------------------
class InferenceModule:
    """Module for running inference and generating results."""
    
    @staticmethod
    def run_inference_mode(pipeline, df):
        """Run inference and generate result tables using pipeline's preprocessing."""
        logger.info("Running INFERENCE mode")
        
        X_train, X_test, y_train, y_test, test_indices, original_indices = pipeline.preprocess_data_exact_jupyter(df)
        
        result_table = InferenceModule.generate_original_result_table(pipeline, X_test, df, test_indices, original_indices)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_table.to_csv(f'{Config.RESULTS_DIR}/final_predictions_{timestamp}.csv', index=False)
        
        fraud_counts = result_table['Fraud_Status'].value_counts()
        logger.info(f"\nFRAUD STATUS DISTRIBUTION:\n{fraud_counts}")
        
        logger.info("Inference completed successfully")
        return result_table
    
    @staticmethod
    def generate_original_result_table(pipeline, X_test, df_original, test_indices, original_indices):
        """Generate the exact result table from the Jupyter notebook."""
        
        X_test_aligned = pipeline.align_features_with_model(X_test)
        if X_test_aligned is None:
            raise ValueError("Feature alignment failed")
        
        fraud_probs = pipeline.model.predict_proba(X_test_aligned)[:, 1] * 100
        fraud_status = ['Fraud' if p > 75 else 'Warning' if p > 50 else 'No' for p in fraud_probs]
        
        threshold = pipeline.compute_transaction_threshold(df_original)
        df_test_subset = df_original.loc[original_indices].reset_index(drop=True)
        triggered_rules = df_test_subset.apply(lambda row: pipeline.identify_triggered_rules(row, threshold), axis=1)
        rule_results = ['Flag' if any(rule != "No Rule Triggered" for rule in rules) else 'No Flag' for rules in triggered_rules]
        
        shap_details = pipeline.get_shap_details(X_test_aligned)
        shap_summaries = [pipeline.get_shap_summary(d) for d in shap_details]
        
        raw_data = X_test.reset_index(drop=True).to_dict('records')
        
        n_samples = len(X_test)
        lengths = {
            'Transaction_ID': len(df_test_subset['Transaction_ID'].values if 'Transaction_ID' in df_test_subset.columns else range(n_samples)),
            'Raw_Transaction_Data': len(raw_data),
            'Triggered_Rule': len(triggered_rules),
            'Rule_Based_Result': len(rule_results),
            'Fraud_Probability': len(fraud_probs),
            'SHAP_Value_Summary': len(shap_summaries),
            'SHAP_Details': len(shap_details),
            'Fraud_Status': len(fraud_status)
        }
        if len(set(lengths.values())) > 1:
            logger.error(f"Mismatched array lengths: {lengths}")
            raise ValueError(f"Mismatched array lengths: {lengths}")
        
        result_df = pd.DataFrame({
            'Transaction_ID': df_test_subset['Transaction_ID'].values if 'Transaction_ID' in df_test_subset.columns else range(n_samples),
            'Raw_Transaction_Data': raw_data,
            'Triggered_Rule': triggered_rules,
            'Rule_Based_Result': rule_results,
            'Fraud_Probability (%)': fraud_probs,
            'SHAP_Value_Summary': shap_summaries,
            'SHAP_Details': shap_details,
            'Fraud_Status': fraud_status
        })
        
        return result_df

class FraudDetectionPipeline:
    """Complete fraud detection pipeline replication"""
    
    def __init__(self):
        self.model = None
        self.feature_order = None
        self.scaler = None
        self.label_encoders = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.df = None
        self.models_loaded = False
        self.data_loaded = False
        self.preprocessing_done = False
        Config.setup_directories()
    
    def load_models(self):
        """Load pre-trained models with correct paths and error handling"""
        try:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, "models", "catboost_fraud_model.cbm")
            
            if not os.path.exists(model_path):
                st.error(f"❌ Model file not found: {model_path}")
                return False
            
            self.model = CatBoostClassifier()
            self.model.load_model(model_path)
            st.success(f"✅ Model loaded: {os.path.basename(model_path)}")
            
            feature_path = os.path.join(current_dir, "models", "catboost_fraud_model_feature_order.pkl")
            if not os.path.exists(feature_path):
                st.error(f"❌ Feature order file not found: {feature_path}")
                return False
            
            with open(feature_path, 'rb') as f:
                self.feature_order = pickle.load(f)
            st.success(f"✅ Feature order loaded ({len(self.feature_order)} features)")
            
            scaler_path = os.path.join(current_dir, "models", "scaler.pkl")
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                st.success("✅ Scaler loaded")
            else:
                self.scaler = None
                st.warning("⚠️ Scaler not found, will create new during preprocessing")
            
            self.models_loaded = True
            return True
            
        except Exception as e:
            st.error(f"❌ Error loading models: {e}")
            logger.error(f"Error loading models: {e}")
            return False
    
    def load_data(self, uploaded_file=None):
        """Load data from uploaded file with validation"""
        try:
            if uploaded_file is not None:
                self.df = pd.read_csv(uploaded_file, encoding='utf-8', on_bad_lines='skip')
                required_columns = ['Is_Fraud', 'Transaction_Amount', 'Account_Balance']
                missing_cols = [col for col in required_columns if col not in self.df.columns]
                if missing_cols:
                    st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
                    return False
                st.success(f"✅ Loaded {len(self.df)} rows, {len(self.df.columns)} columns")
                missing_values = self.df.isnull().sum().sum()
                if missing_values > 0:
                    st.warning(f"⚠️ {missing_values} missing values detected")
                self.data_loaded = True
                return True
            else:
                st.warning("⚠️ Please upload a CSV file")
                return False
        except Exception as e:
            st.error(f"❌ Error loading data: {e}")
            logger.error(f"Error loading data: {e}")
            return False
    
    def reset_data(self):
        """Reset loaded data and preprocessing state"""
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.data_loaded = False
        self.preprocessing_done = False
        st.session_state.data_upload = None
        st.success("✅ Data reset successfully")
    
    def display_data_info(self):
        """Display comprehensive data information"""
        if self.df is None:
            st.warning("⚠️ No data loaded. Please load data first.")
            return
        
        st.subheader("📋 Data Overview", anchor="data-overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rows", f"{len(self.df):,}")
        with col2:
            st.metric("Total Columns", len(self.df.columns))
        with col3:
            st.metric("Memory Usage", f"{self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        with col4:
            missing_values = self.df.isnull().sum().sum()
            st.metric("Missing Values", f"{missing_values:,}")
        
        with st.expander("🔍 Detailed Data Insights", expanded=False):
            tab1, tab2, tab3, tab4 = st.tabs(["Preview", "Data Types", "Missing Values", "Summary Stats"])
            with tab1:
                st.dataframe(self.df.head(10), use_container_width=True)
            with tab2:
                dtype_df = pd.DataFrame({
                    'Column': self.df.columns,
                    'Data Type': self.df.dtypes,
                    'Unique Values': self.df.nunique()
                })
                st.dataframe(dtype_df, use_container_width=True)
            with tab3:
                missing_df = pd.DataFrame({
                    'Column': self.df.columns,
                    'Missing Values': self.df.isnull().sum(),
                    'Missing %': (self.df.isnull().sum() / len(self.df) * 100).round(2)
                })
                st.dataframe(missing_df, use_container_width=True)
            with tab4:
                st.dataframe(self.df.describe(), use_container_width=True)
    
    def preprocess_data_exact_jupyter(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Index, pd.Index]:
        """Exact replication of Jupyter notebook preprocessing with robust NaN handling"""
        df_processed = df.copy()
        df_processed = df_processed.reset_index()
        
        initial_nan = df_processed.isnull().sum()
        logger.info(f"Initial NaN values:\n{initial_nan[initial_nan > 0]}")
        
        single_value_columns = [col for col in df_processed.columns if df_processed[col].nunique() == 1]
        df_processed = df_processed.drop(columns=single_value_columns)
        logger.info(f"Removed single-value columns: {single_value_columns}")
        
        columns_to_drop = ['Customer_Contact', 'Customer_Email', 'Customer_Name',
                         'Customer_ID', 'Transaction_Location', 'Bank_Branch', 'Merchant_ID']
        columns_to_drop = [col for col in columns_to_drop if col in df_processed.columns]
        df_processed = df_processed.drop(columns=columns_to_drop, errors='ignore')
        logger.info(f"Dropped columns: {columns_to_drop}")
        
        numerical_columns = df_processed.select_dtypes(include=['float64', 'int64']).columns
        if numerical_columns.size > 0:
            num_imputer = SimpleImputer(strategy='median')
            df_processed[numerical_columns] = num_imputer.fit_transform(df_processed[numerical_columns])
            logger.info(f"Imputed numerical columns: {numerical_columns.tolist()}")
        
        categorical_columns = df_processed.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'Is_Fraud':
                if df_processed[col].isnull().any():
                    mode_val = df_processed[col].mode()[0] if not df_processed[col].mode().empty else 'Unknown'
                    df_processed[col] = df_processed[col].fillna(mode_val)
                    logger.info(f"Imputed {col} with mode: {mode_val}")
        
        if 'Transaction_Date' in df_processed.columns:
            df_processed['Transaction_Date'] = pd.to_datetime(df_processed['Transaction_Date'], errors='coerce')
            df_processed['Transaction_Day'] = df_processed['Transaction_Date'].dt.day
            df_processed['Transaction_Month'] = df_processed['Transaction_Date'].dt.month
            df_processed['Transaction_Year'] = df_processed['Transaction_Date'].dt.year
            for col in ['Transaction_Day', 'Transaction_Month', 'Transaction_Year']:
                if col in df_processed.columns and df_processed[col].isnull().any():
                    df_processed[col] = df_processed[col].fillna(df_processed[col].median())
                    logger.info(f"Imputed {col} with median")
        
        if 'Transaction_Time' in df_processed.columns:
            df_processed['Transaction_Time'] = pd.to_datetime(df_processed['Transaction_Time'], errors='coerce')
            df_processed['Transaction_Hour'] = df_processed['Transaction_Time'].dt.hour
            df_processed['Transaction_Minute'] = df_processed['Transaction_Time'].dt.minute
            df_processed['Transaction_Second'] = df_processed['Transaction_Time'].dt.second
            for col in ['Transaction_Hour', 'Transaction_Minute', 'Transaction_Second']:
                if col in df_processed.columns and df_processed[col].isnull().any():
                    df_processed[col] = df_processed[col].fillna(df_processed[col].median())
                    logger.info(f"Imputed {col} with median")
        
        df_processed = df_processed.drop(columns=['Transaction_Date', 'Transaction_Time'], errors='ignore')
        
        single_value_cols = [col for col in df_processed.columns if df_processed[col].nunique() == 1]
        df_processed = df_processed.drop(columns=single_value_cols, errors='ignore')
        logger.info(f"Removed single-value columns after datetime: {single_value_cols}")
        
        categorical_columns = df_processed.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col != 'Is_Fraud':
                df_processed[col] = df_processed[col].fillna('Unknown')
                self.label_encoders[col] = LabelEncoder()
                df_processed[col] = self.label_encoders[col].fit_transform(df_processed[col].astype(str))
                logger.info(f"Label encoded column: {col}")
        
        if df_processed.isnull().sum().sum() > 0:
            nan_columns = df_processed.columns[df_processed.isnull().any()].tolist()
            st.error(f"❌ NaN values remain in columns: {nan_columns}")
            logger.error(f"NaN values remain in columns: {nan_columns}")
            raise ValueError(f"NaN values remain in columns: {nan_columns}")
        
        if 'Is_Fraud' not in df_processed.columns:
            raise ValueError("Target column 'Is_Fraud' not found")
        
        X = df_processed.drop(['Is_Fraud', 'index'], axis=1, errors='ignore')
        y = df_processed['Is_Fraud']
        original_indices = df_processed['index']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        original_test_indices = original_indices[X_test.index]
        
        if X_train.isnull().sum().sum() > 0 or X_test.isnull().sum().sum() > 0:
            raise ValueError("NaN values detected in X_train or X_test before SMOTE")
        
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        logger.info("SMOTE resampling completed")
        
        X_train_res = pd.DataFrame(X_train_res, columns=X_train.columns)
        resampled_indices = pd.Series(range(len(X_train_res)))
        
        X_train_res = X_train_res.drop(columns=['Gender', 'Age'], errors='ignore')
        X_test = X_test.drop(columns=['Gender', 'Age'], errors='ignore')
        logger.info("Dropped Gender and Age columns")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_train_res, y_train_res,
            test_size=0.2,
            random_state=42,
            stratify=y_train_res
        )
        test_indices = X_test.index
        original_indices_mapped = [original_test_indices.iloc[i % len(original_test_indices)] for i in range(len(X_test))]
        
        numeric_features = [
            'Transaction_Amount', 'Account_Balance',
            'Transaction_Day', 'Transaction_Hour',
            'Transaction_Minute', 'Transaction_Second'
        ]
        numeric_features = [col for col in numeric_features if col in X_train.columns]
        
        if numeric_features:
            if self.scaler is None:
                self.scaler = StandardScaler()
                X_train[numeric_features] = self.scaler.fit_transform(X_train[numeric_features])
                with open(os.path.join('models', 'scaler.pkl'), 'wb') as f:
                    pickle.dump(self.scaler, f)
            else:
                X_train[numeric_features] = self.scaler.transform(X_train[numeric_features])
            X_test[numeric_features] = self.scaler.transform(X_test[numeric_features])
            logger.info(f"Scaled numerical features: {numeric_features}")
        
        self.feature_order = X_train.columns.tolist()
        with open(os.path.join('models', 'catboost_fraud_model_feature_order.pkl'), 'wb') as f:
            pickle.dump(self.feature_order, f)
        logger.info(f"Saved feature order: {self.feature_order}")
        
        logger.info(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
        return X_train, X_test, y_train, y_test, test_indices, original_indices_mapped
    
    def align_features_with_model(self, X):
        """Align features with the model's expected feature order"""
        if self.feature_order is None:
            logger.warning("Feature order not loaded, using input columns")
            return X
        
        X_aligned = pd.DataFrame(index=X.index)
        for feature in self.feature_order:
            X_aligned[feature] = X[feature] if feature in X.columns else 0
        X_aligned = X_aligned[self.feature_order]
        return X_aligned
    
    def run_preprocessing(self):
        """Run the EXACT preprocessing pipeline from Jupyter notebook"""
        if self.df is None:
            st.warning("⚠️ Please load data first.")
            return None
        
        st.subheader("🔄 Data Preprocessing Pipeline", anchor="preprocessing")
        
        with st.spinner("Running preprocessing..."):
            try:
                X_train, X_test, y_train, y_test, _, _ = self.preprocess_data_exact_jupyter(self.df)
                
                self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test
                self.preprocessing_done = True
                
                st.success("🎉 Preprocessing completed successfully!")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Training Samples", f"{len(X_train):,}")
                with col2:
                    st.metric("Test Samples", f"{len(X_test):,}")
                with col3:
                    st.metric("Features", X_train.shape[1])
                with col4:
                    st.metric("Fraud Rate", f"{(y_train.sum()/len(y_train)*100):.2f}%")
                
                with st.expander("📋 Preprocessing Details"):
                    st.write(f"**Removed Columns**: {', '.join([col for col in self.df.columns if col not in X_train.columns])}")
                    st.write(f"**Encoded Columns**: {', '.join(self.label_encoders.keys())}")
                    st.write(f"**Scaled Features**: {', '.join([col for col in X_train.columns if col in ['Transaction_Amount', 'Account_Balance', 'Transaction_Day', 'Transaction_Hour', 'Transaction_Minute', 'Transaction_Second']])}")
                
                return X_train, X_test, y_train, y_test
                
            except Exception as e:
                st.error(f"❌ Preprocessing failed: {e}")
                logger.error(f"Preprocessing failed: {e}")
                return None
    
    def run_eda(self):
        """Enhanced Exploratory Data Analysis"""
        if self.df is None:
            st.warning("⚠️ Please load data first.")
            return
        
        st.header("📊 Exploratory Data Analysis", anchor="eda")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Transactions", f"{len(self.df):,}")
        with col2:
            st.metric("Features", len(self.df.columns))
        with col3:
            fraud_count = self.df['Is_Fraud'].sum() if 'Is_Fraud' in self.df.columns else 0
            st.metric("Fraud Cases", f"{fraud_count:,}")
        with col4:
            fraud_rate = (fraud_count / len(self.df)) * 100 if 'Is_Fraud' in self.df.columns else 0
            st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
        
        if 'Is_Fraud' in self.df.columns:
            with st.expander("🎯 Target Variable Analysis", expanded=True):
                col1, col2 = st.columns(2)
                with col1:
                    fraud_counts = self.df['Is_Fraud'].value_counts()
                    fig_pie = px.pie(
                        values=fraud_counts.values,
                        names=['Non-Fraud', 'Fraud'],
                        title="Fraud Distribution",
                        color_discrete_sequence=['#10b981', '#ef4444']
                    )
                    fig_pie.update_traces(textinfo='percent+label')
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col2:
                    fig_bar = px.bar(
                        x=['Non-Fraud', 'Fraud'],
                        y=fraud_counts.values,
                        title="Fraud Cases Count",
                        color=['Non-Fraud', 'Fraud'],
                        color_discrete_sequence=['#10b981', '#ef4444']
                    )
                    fig_bar.update_layout(xaxis_title="Fraud Status", yaxis_title="Count")
                    st.plotly_chart(fig_bar, use_container_width=True)
        
        with st.expander("📈 Transaction Amount Analysis"):
            if 'Transaction_Amount' in self.df.columns:
                col1, col2 = st.columns(2)
                with col1:
                    fig_hist = px.histogram(
                        self.df,
                        x='Transaction_Amount',
                        color='Is_Fraud' if 'Is_Fraud' in self.df.columns else None,
                        title="Transaction Amount Distribution",
                        nbins=50,
                        color_discrete_sequence=['#10b981', '#ef4444']
                    )
                    fig_hist.update_layout(xaxis_title="Transaction Amount", yaxis_title="Count")
                    st.plotly_chart(fig_hist, use_container_width=True)
                
                with col2:
                    fig_box = px.box(
                        self.df,
                        x='Is_Fraud' if 'Is_Fraud' in self.df.columns else None,
                        y='Transaction_Amount',
                        title="Transaction Amount by Fraud Status",
                        color='Is_Fraud' if 'Is_Fraud' in self.df.columns else None,
                        color_discrete_sequence=['#10b981', '#ef4444']
                    )
                    fig_box.update_layout(xaxis_title="Fraud Status", yaxis_title="Transaction Amount")
                    st.plotly_chart(fig_box, use_container_width=True)
        
        with st.expander("⏰ Time-Based Analysis"):
            if 'Transaction_Hour' in self.df.columns or 'Transaction_Date' in self.df.columns:
                col1, col2 = st.columns(2)
                if 'Transaction_Hour' in self.df.columns:
                    with col1:
                        fig_hour = px.histogram(
                            self.df,
                            x='Transaction_Hour',
                            color='Is_Fraud' if 'Is_Fraud' in self.df.columns else None,
                            title="Transactions by Hour",
                            nbins=24,
                            color_discrete_sequence=['#10b981', '#ef4444']
                        )
                        fig_hour.update_layout(xaxis_title="Hour of Day", yaxis_title="Count")
                        st.plotly_chart(fig_hour, use_container_width=True)
                
                if 'Transaction_Date' in self.df.columns:
                    self.df['Transaction_Date'] = pd.to_datetime(self.df['Transaction_Date'], errors='coerce')
                    self.df['Transaction_Month'] = self.df['Transaction_Date'].dt.month
                    with col2:
                        fig_month = px.histogram(
                            self.df,
                            x='Transaction_Month',
                            color='Is_Fraud' if 'Is_Fraud' in self.df.columns else None,
                            title="Transactions by Month",
                            nbins=12,
                            color_discrete_sequence=['#10b981', '#ef4444']
                        )
                        fig_month.update_layout(xaxis_title="Month", yaxis_title="Count")
                        st.plotly_chart(fig_month, use_container_width=True)
        
        with st.expander("🔗 Correlation Analysis"):
            numeric_cols = self.df.select_dtypes(include=['float64', 'int64']).columns
            if len(numeric_cols) > 1:
                corr = self.df[numeric_cols].corr()
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax)
                plt.title("Correlation Heatmap", fontsize=16, fontweight='bold')
                st.pyplot(fig)
            else:
                st.info("Not enough numerical columns for correlation analysis.")
        
        with st.expander("📊 Categorical Feature Analysis"):
            categorical_cols = self.df.select_dtypes(include=['object']).columns
            categorical_cols = [col for col in categorical_cols if col not in ['Is_Fraud', 'Transaction_Description']]
            if categorical_cols:
                selected_col = st.selectbox("Select Categorical Feature", categorical_cols)
                if selected_col:
                    fig_cat = px.histogram(
                        self.df,
                        x=selected_col,
                        color='Is_Fraud' if 'Is_Fraud' in self.df.columns else None,
                        title=f"{selected_col} Distribution",
                        color_discrete_sequence=['#10b981', '#ef4444']
                    )
                    fig_cat.update_layout(xaxis_title=selected_col, yaxis_title="Count")
                    st.plotly_chart(fig_cat, use_container_width=True)
            else:
                st.info("No categorical features available for analysis.")
    
    def run_model_evaluation(self):
        """Enhanced model evaluation with feature alignment"""
        if not self.models_loaded:
            st.warning("⚠️ Please load models first.")
            return
        if not self.preprocessing_done:
            st.warning("⚠️ Please run preprocessing first.")
            return
        
        st.header("📈 Model Evaluation", anchor="evaluation")
        
        with st.spinner("Evaluating model performance..."):
            try:
                X_test_aligned = self.align_features_with_model(self.X_test)
                if X_test_aligned is None:
                    return
                
                y_pred = self.model.predict(X_test_aligned)
                y_prob = self.model.predict_proba(X_test_aligned)[:, 1]
                
                accuracy = accuracy_score(self.y_test, y_pred)
                roc_auc = roc_auc_score(self.y_test, y_prob)
                f1 = f1_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred)
                recall = recall_score(self.y_test, y_pred)
                cm = confusion_matrix(self.y_test, y_pred)
                tn, fp, fn, tp = cm.ravel()
                
                st.subheader("🎯 Performance Metrics")
                col1, col2, col3, col4, col5 = st.columns(5)
                col1.metric("Accuracy", f"{accuracy:.4f}")
                col2.metric("ROC AUC", f"{roc_auc:.4f}")
                col3.metric("F1 Score", f"{f1:.4f}")
                col4.metric("Precision", f"{precision:.4f}")
                col5.metric("Recall", f"{recall:.4f}")
                
                st.subheader("📊 Confusion Matrix")
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                           annot_kws={"size": 12}, cbar=False)
                ax.set_xlabel('Predicted', fontsize=12)
                ax.set_ylabel('Actual', fontsize=12)
                plt.title("Confusion Matrix", fontsize=14, fontweight='bold')
                st.pyplot(fig)
                
                st.subheader("📈 ROC Curve")
                fpr, tpr, _ = roc_curve(self.y_test, y_prob)
                roc_auc = auc(fpr, tpr)
                
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(
                    x=fpr, y=tpr, mode='lines',
                    name=f'ROC Curve (AUC = {roc_auc:.4f})',
                    line=dict(color='#2563eb', width=3)
                ))
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1], mode='lines',
                    name='Random Classifier',
                    line=dict(color='#94a3b8', width=2, dash='dash')
                ))
                fig_roc.update_layout(
                    title='Receiver Operating Characteristic (ROC) Curve',
                    xaxis_title='False Positive Rate',
                    yaxis_title='True Positive Rate',
                    hovermode='closest'
                )
                st.plotly_chart(fig_roc, use_container_width=True)
                
                with st.expander("📋 Detailed Classification Report"):
                    report = classification_report(self.y_test, y_pred, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df.round(4), use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Model evaluation failed: {e}")
                logger.error(f"Model evaluation failed: {e}")
    
    def run_shap_analysis(self):
        """Enhanced SHAP analysis for model interpretability"""
        if not self.models_loaded:
            st.warning("⚠️ Please load models first.")
            return
        if not self.preprocessing_done:
            st.warning("⚠️ Please run preprocessing first.")
            return
        
        st.header("🔍 SHAP Analysis", anchor="shap")
        
        with st.spinner("Generating SHAP explanations..."):
            try:
                X_test_aligned = self.align_features_with_model(self.X_test)
                if X_test_aligned is None:
                    return
                
                explainer = shap.TreeExplainer(self.model)
                shap_values = explainer.shap_values(X_test_aligned)
                
                st.subheader("🌍 Global Feature Importance")
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.summary_plot(shap_values, X_test_aligned, plot_type="bar", show=False)
                plt.title('Global Feature Importance (SHAP)', fontsize=16, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
                
                st.subheader("🔍 SHAP Summary Plot")
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.summary_plot(shap_values, X_test_aligned, show=False)
                plt.title('SHAP Summary Plot', fontsize=16, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
                
                st.subheader("🔎 Individual Prediction Explanation")
                sample_idx = st.slider("Select Sample Index", 0, len(X_test_aligned)-1, 0)
                fig, ax = plt.subplots(figsize=(10, 4))
                shap.force_plot(explainer.expected_value, shap_values[sample_idx], X_test_aligned.iloc[sample_idx], show=False, matplotlib=True)
                plt.title(f"SHAP Force Plot for Sample {sample_idx}", fontsize=14, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"❌ SHAP analysis failed: {e}")
                logger.error(f"SHAP analysis failed: {e}")
    
    def run_feature_importance(self):
        """Enhanced feature importance analysis"""
        if not self.models_loaded:
            st.warning("⚠️ Please load models first.")
            return
        
        st.header("🎯 Feature Importance Analysis", anchor="feature-importance")
        
        try:
            importance = self.model.get_feature_importance()
            feature_names = self.feature_order if self.feature_order else [f"Feature_{i}" for i in range(len(importance))]
            
            min_length = min(len(importance), len(feature_names))
            importance = importance[:min_length]
            feature_names = feature_names[:min_length]
            
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=True)
            
            top_n = st.slider("Select Number of Top Features", 5, min(len(importance_df), 20), 15)
            top_features = importance_df.tail(top_n)
            fig = px.bar(
                top_features,
                x='Importance',
                y='Feature',
                title=f'Top {top_n} Feature Importance',
                orientation='h',
                color='Importance',
                color_continuous_scale='Blues'
            )
            fig.update_layout(
                xaxis_title="Importance Score",
                yaxis_title="Feature",
                coloraxis_colorbar_title="Importance"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            with st.expander("📋 Full Feature Importance Table"):
                st.dataframe(
                    importance_df.sort_values('Importance', ascending=False),
                    use_container_width=True,
                    column_config={
                        "Importance": st.column_config.NumberColumn(format="%.4f")
                    }
                )
                
                csv = importance_df.to_csv(index=False)
                st.download_button(
                    label="📥 Export Feature Importance",
                    data=csv,
                    file_name="feature_importance.csv",
                    mime="text/csv",
                    key="export_features",
                    help="Download feature importance as CSV"
                )
                
        except Exception as e:
            st.error(f"❌ Feature importance analysis failed: {e}")
            logger.error(f"Feature importance analysis failed: {e}")
    
    def compute_transaction_threshold(self, df: pd.DataFrame) -> float:
        """Compute threshold for high transaction amount rule"""
        if 'Transaction_Amount' not in df.columns:
            return 0
        q1 = df['Transaction_Amount'].quantile(0.25)
        q3 = df['Transaction_Amount'].quantile(0.75)
        iqr = q3 - q1
        iqr_thresh = q3 + 1.5 * iqr
        p99_thresh = df['Transaction_Amount'].quantile(0.99)
        return max(iqr_thresh, p99_thresh)
    
    def identify_triggered_rules(self, row: pd.Series, threshold: float) -> List[str]:
        """Identify which rules are triggered for a transaction"""
        rules_triggered = []
        
        if row.get('Transaction_Amount', 0) > threshold:
            rules_triggered.append("High Amount")
        
        if row.get('Transaction_Hour', 12) < 8 or row.get('Transaction_Hour', 12) > 20:
            rules_triggered.append("Off Hours")
        
        if row.get('Transaction_Amount', 0) > row.get('Account_Balance', 0):
            rules_triggered.append("Overdraft")
        
        desc = str(row.get('Transaction_Description', '')).lower()
        suspicious_keywords = ['urgent', 'refund', 'donation', 'unknown', 'verify']
        if any(kw in desc for kw in suspicious_keywords):
            rules_triggered.append("Suspicious Description")
        
        if row.get('Account_Type', '') == 'savings' and row.get('Transaction_Amount', 0) > 20000:
            rules_triggered.append("High Savings Transfer")
        
        return rules_triggered if rules_triggered else ["No Rule Triggered"]
    
    def get_shap_details(self, X):
        """Get SHAP feature importance details for each prediction"""
        try:
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X)
            top_n = 3
            details = []
            for i in range(X.shape[0]):
                shap_row = shap_values[i]
                top_indices = np.argsort(np.abs(shap_row))[-top_n:][::-1]
                detail = {X.columns[j]: float(shap_row[j]) for j in top_indices}
                details.append(detail)
            return details
        except Exception as e:
            logger.error(f"Error generating SHAP explanations: {e}")
            return [{} for _ in range(X.shape[0])]
    
    def get_shap_summary(self, shap_detail: Dict) -> str:
        """Convert SHAP details to a readable summary"""
        return ', '.join([f"{k}: {v:.2f}" for k, v in shap_detail.items()])
    
    def run_inference(self, input_data=None):
        """Run inference on new data with feature alignment"""
        if not self.models_loaded:
            st.warning("⚠️ Please load models first.")
            return None, None, None, None, None
        
        try:
            input_df = pd.DataFrame([input_data])
            
            for col, encoder in self.label_encoders.items():
                if col in input_df.columns:
                    valid_categories = encoder.classes_
                    mode_value = valid_categories[0]
                    input_df[col] = input_df[col].astype(str).apply(
                        lambda x: x if x in valid_categories else mode_value
                    )
                    input_df[col] = encoder.transform(input_df[col])
                    logger.info(f"Applied label encoding to {col}")
            
            numerical_columns = input_df.select_dtypes(include=['float64', 'int64']).columns
            if numerical_columns.size > 0:
                num_imputer = SimpleImputer(strategy='median')
                input_df[numerical_columns] = num_imputer.fit_transform(input_df[numerical_columns])
            
            numeric_features = [
                'Transaction_Amount', 'Account_Balance',
                'Transaction_Day', 'Transaction_Hour',
                'Transaction_Minute', 'Transaction_Second'
            ]
            numeric_features = [col for col in numeric_features if col in input_df.columns]
            if numeric_features and self.scaler:
                input_df[numeric_features] = self.scaler.transform(input_df[numeric_features])
                logger.info(f"Scaled numerical features for inference: {numeric_features}")
            
            input_df_aligned = self.align_features_with_model(input_df)
            if input_df_aligned is None:
                return None, None, None, None, None
            
            fraud_prob = self.model.predict_proba(input_df_aligned)[:, 1][0] * 100
            fraud_status = 'Fraud' if fraud_prob > 75 else 'Warning' if fraud_prob > 50 else 'No'
            
            shap_details = self.get_shap_details(input_df_aligned)
            shap_summary = self.get_shap_summary(shap_details[0])
            
            threshold = self.compute_transaction_threshold(self.df) if self.df is not None else 0
            triggered_rules = self.identify_triggered_rules(input_data, threshold)
            rule_result = 'Flag' if any(rule != "No Rule Triggered" for rule in triggered_rules) else 'No Flag'
            
            return fraud_status, fraud_prob, shap_summary, rule_result, triggered_rules
        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
            logger.error(f"Prediction failed: {e}")
            return None, None, None, None, None

def main():
    st.markdown('<h1 class="main-header">🛡️ Fraud Detection Analytics Dashboard</h1>',
                unsafe_allow_html=True)
    
    if 'pipeline' not in st.session_state:
        st.session_state.pipeline = FraudDetectionPipeline()
    
    pipeline = st.session_state.pipeline
    
    with st.sidebar:
        st.markdown(
            '<img src="https://via.placeholder.com/90/2563eb/ffffff?text=FD" class="sidebar-logo" alt="Fraud Detection Logo">',
            unsafe_allow_html=True
        )
        st.markdown('<div class="sidebar-section-header">Fraud Detection Hub</div>', unsafe_allow_html=True)
        st.markdown("---")
        
        # System Status
        st.markdown('<div class="sidebar-section-header">📊 System Status</div>', unsafe_allow_html=True)
        status_col1, status_col2, status_col3 = st.columns(3)
        with status_col1:
            st.markdown(f'<span class="status-indicator {"status-ready" if pipeline.data_loaded else "status-not-ready"}"></span>Data',
                        unsafe_allow_html=True)
        with status_col2:
            st.markdown(f'<span class="status-indicator {"status-ready" if pipeline.models_loaded else "status-not-ready"}"></span>Models',
                        unsafe_allow_html=True)
        with status_col3:
            st.markdown(f'<span class="status-indicator {"status-ready" if pipeline.preprocessing_done else "status-warning"}"></span>Processed',
                        unsafe_allow_html=True)
        
        progress = sum([pipeline.data_loaded, pipeline.models_loaded, pipeline.preprocessing_done]) / 3 * 100
        st.markdown(f"""
        <div class="progress-bar">
            <div class="progress-bar-fill" style="width: {progress}%"></div>
        </div>
        <small>Pipeline Progress: {progress:.0f}%</small>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Data Management
        with st.expander("📁 Data Management", expanded=True):
            if not pipeline.data_loaded:
                uploaded_file = st.file_uploader(
                    "Upload CSV Data",
                    type="csv",
                    key="data_upload",
                    help="Upload a CSV file with transaction data (must include 'Is_Fraud', 'Transaction_Amount', 'Account_Balance')"
                )
                if uploaded_file is not None:
                    with st.spinner("Loading data..."):
                        if pipeline.load_data(uploaded_file=uploaded_file):
                            st.rerun()
            else:
                st.success("✅ Data Loaded")
                if st.button("🔄 Reset Data", key="reset_data", type="secondary", help="Clear loaded data and upload a new file"):
                    pipeline.reset_data()
                    st.rerun()
        
        # Model Management
        with st.expander("🤖 Model Management", expanded=True):
            if not pipeline.models_loaded:
                if st.button("🔄 Load Models", key="load_models", type="primary", help="Load pre-trained CatBoost model and artifacts"):
                    with st.spinner("Loading models..."):
                        if pipeline.load_models():
                            st.rerun()
            else:
                st.success("✅ Models Loaded")
        
        # Analysis Modules
        with st.expander("🧩 Analysis Modules", expanded=True):
            modules = [
                ("data_loading", "📥", "Data Loading", "Load and view transaction data", True),
                ("preprocessing", "🔄", "Preprocessing", "Clean and prepare data", pipeline.data_loaded),
                ("eda", "📊", "EDA", "Explore data patterns", pipeline.data_loaded),
                ("evaluation", "📈", "Evaluation", "Evaluate model performance", pipeline.models_loaded and pipeline.preprocessing_done),
                ("shap", "🔍", "SHAP Analysis", "Explain model predictions", pipeline.models_loaded and pipeline.preprocessing_done),
                ("feature_importance", "🎯", "Feature Importance", "View feature importance", pipeline.models_loaded),
                ("prediction", "🚀", "Prediction", "Predict fraud for single transaction", pipeline.models_loaded),
                ("inference", "🔎", "Full Inference", "Run inference on test data", pipeline.models_loaded and pipeline.preprocessing_done)
            ]
            
            for module_id, icon, name, description, is_available in modules:
                button_label = f"{icon} {name}"
                if st.button(
                    button_label,
                    key=module_id,
                    disabled=not is_available,
                    help=description if is_available else "Complete prerequisite steps"
                ):
                    st.session_state.current_module = module_id
                    st.rerun()
        
        # Help Section
        with st.expander("ℹ️ Help & Support", expanded=False):
            st.markdown("""
            <div class="help-tooltip">
                <strong>User Guide:</strong><br>
                1. Upload a CSV file under Data Management.<br>
                2. Load pre-trained models in Model Management.<br>
                3. Run preprocessing before evaluation or inference.<br>
                4. Use Analysis Modules to explore data or make predictions.<br>
                5. Export results where available.<br>
                <br>
                <strong>Contact Support:</strong><br>
                Email: support@xai.com<br>
                Documentation: <a href="https://x.ai/docs" target="_blank">xAI Docs</a>
            </div>
            """, unsafe_allow_html=True)
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #475569; font-size: 0.85rem;">
            <p>Powered by SMART AI Team</p>
            <p> © 2025</p>
        </div>
        """, unsafe_allow_html=True)
    
    if 'current_module' not in st.session_state:
        st.session_state.current_module = "data_loading"
    
    current_module = st.session_state.current_module
    module_headers = {
        "data_loading": "📥 Data Loading",
        "preprocessing": "🔄 Data Preprocessing",
        "eda": "📊 Exploratory Data Analysis",
        "evaluation": "📈 Model Evaluation",
        "shap": "🔍 SHAP Analysis",
        "feature_importance": "🎯 Feature Importance",
        "prediction": "🚀 Fraud Prediction",
        "inference": "🔎 Transaction Inference"
    }
    
    st.subheader(f"{module_headers[current_module]}")
    
    if current_module == "data_loading":
        render_data_loading(pipeline)
    elif current_module == "preprocessing":
        render_preprocessing(pipeline)
    elif current_module == "eda":
        render_eda(pipeline)
    elif current_module == "evaluation":
        render_evaluation(pipeline)
    elif current_module == "shap":
        render_shap(pipeline)
    elif current_module == "feature_importance":
        render_feature_importance(pipeline)
    elif current_module == "prediction":
        render_prediction(pipeline)
    elif current_module == "inference":
        render_inference(pipeline)

def render_data_loading(pipeline):
    st.info("💡 Manage your transaction data")
    
    if not pipeline.data_loaded:
        st.warning("⚠️ Please upload a CSV file using the 'Data Management' section in the sidebar.")
        st.markdown("""
        ### 📋 Data Requirements
        - **Format**: CSV
        - **Required Columns**:
            - Is_Fraud (binary)
            - Transaction_Amount (numeric)
            - Account_Balance (numeric)
        - **Optional Columns**:
            - Transaction_Date, Transaction_Time
            - Transaction_Type, Account_Type
            - Transaction_Description
        - Missing values are handled automatically
        """)
    else:
        pipeline.display_data_info()
        if st.button("🔄 Reset Data", type="secondary", help="Clear loaded data to upload a new file"):
            pipeline.reset_data()
            st.rerun()

def render_preprocessing(pipeline):
    if not pipeline.data_loaded:
        st.warning("⚠️ Please load data first.")
        return
    st.info("🔧 Run the preprocessing pipeline to prepare data for analysis")
    if st.button("🚀 Run Preprocessing", type="primary", help="Process data with cleaning, encoding, and scaling"):
        with st.spinner("Running preprocessing..."):
            result = pipeline.run_preprocessing()
            if result is not None:
                st.balloons()
                st.success("✅ Preprocessing completed!")

def render_eda(pipeline):
    if not pipeline.data_loaded:
        st.warning("⚠️ Please load data first.")
        return
    pipeline.run_eda()

def render_evaluation(pipeline):
    if not pipeline.models_loaded:
        st.warning("⚠️ Please load models first.")
        return
    if not pipeline.preprocessing_done:
        st.warning("⚠️ Please run preprocessing first.")
        return
    pipeline.run_model_evaluation()

def render_shap(pipeline):
    if not pipeline.models_loaded:
        st.warning("⚠️ Please load models first.")
        return
    if not pipeline.preprocessing_done:
        st.warning("⚠️ Please run preprocessing first.")
        return
    pipeline.run_shap_analysis()

def render_feature_importance(pipeline):
    if not pipeline.models_loaded:
        st.warning("⚠️ Please load models first.")
        return
    pipeline.run_feature_importance()

def render_prediction(pipeline):
    if not pipeline.models_loaded:
        st.warning("⚠️ Please load models first.")
        return
    
    st.info("🔍 Enter transaction details to predict fraud risk")
    
    with st.form("prediction_form"):
        st.markdown("### Transaction Details")
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input(
                "💰 Transaction Amount",
                min_value=0.0,
                value=100.0,
                step=10.0,
                help="Enter the transaction amount in USD"
            )
            balance = st.number_input(
                "💳 Account Balance",
                min_value=0.0,
                value=1000.0,
                step=100.0,
                help="Enter the account balance before transaction"
            )
            time_of_day = st.slider(
                "⏰ Transaction Hour",
                0, 23, 12,
                help="Select the hour of the transaction (0-23)"
            )
        with col2:
            transaction_day = st.slider(
                "📅 Transaction Day",
                1, 31, 15,
                help="Select the day of the month"
            )
            transaction_month = st.slider(
                "📅 Transaction Month",
                1, 12, 6,
                help="Select the month"
            )
            transaction_year = st.number_input(
                "📅 Transaction Year",
                min_value=2000, max_value=2025, value=2025,
                help="Enter the year"
            )
        
        col3, col4 = st.columns(2)
        with col3:
            transaction_type = st.selectbox(
                "💸 Transaction Type",
                ["POS", "Online", "ATM", "Transfer"],
                help="Select the type of transaction",
                key="inf_transaction_type"
            )
        with col4:
            account_type = st.selectbox(
                "🏦 Account Type",
                ["savings", "checking", "credit"],
                help="Select the account type",
                key="inf_account_type"
            )
        
        description = st.text_area(
            "📝 Transaction Description",
            value="Purchase",
            height=100,
            help="Enter a brief description of the transaction"
        )
        
        submitted = st.form_submit_button("🎯 Predict Fraud", type="primary")
        
        if submitted:
            input_data = {
                'Transaction_Amount': amount,
                'Transaction_Hour': time_of_day,
                'Account_Balance': balance,
                'Transaction_Day': transaction_day,
                'Transaction_Month': transaction_month,
                'Transaction_Year': transaction_year,
                'Transaction_Type': transaction_type,
                'Account_Type': account_type,
                'Transaction_Description': description,
                'Transaction_Minute': 0,
                'Transaction_Second': 0
            }
            
            fraud_status, fraud_prob, shap_summary, rule_result, triggered_rules = pipeline.run_inference(input_data=input_data)
            
            if fraud_status is not None:
                st.session_state.single_inference_results = {
                    'fraud_status': fraud_status,
                    'fraud_prob': fraud_prob,
                    'shap_summary': shap_summary,
                    'rule_result': rule_result,
                    'triggered_rules': triggered_rules
                }
                
                st.markdown("---")
                st.subheader("📊 Prediction Results")
                
                col1, col2 = st.columns([1, 2])
                with col1:
                    if fraud_status == 'Fraud':
                        st.error("🚨 **FRAUD DETECTED**")
                    elif fraud_status == 'Warning':
                        st.warning("⚠️ **WARNING**")
                    else:
                        st.success("✅ **LEGITIMATE**")
                    st.metric("Fraud Probability", f"{fraud_prob:.1f}%")
                    st.metric("Rule-Based Result", rule_result)
                
                with col2:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=fraud_prob,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Fraud Probability (%)"},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "#2563eb"},
                            'steps': [
                                {'range': [0, 50], 'color': "#10b981"},
                                {'range': [50, 75], 'color': "#f59e0b"},
                                {'range': [75, 100], 'color': "#ef4444"}
                            ],
                            'threshold': {
                                'line': {'color': "black", 'width': 4},
                                'value': fraud_prob
                            }
                        }
                    ))
                    st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("### Detailed Results")
                tab1, tab2 = st.tabs(["Rule-Based Results", "SHAP Explanation"])
                with tab1:
                    rules_df = pd.DataFrame({'Triggered Rule': triggered_rules})
                    st.dataframe(
                        rules_df,
                        use_container_width=True,
                        column_config={"Triggered Rule": st.column_config.TextColumn("Triggered Rules")},
                        hide_index=True
                    )
                with tab2:
                    st.markdown("**SHAP Explanation**")
                    st.write(shap_summary if shap_summary else "No SHAP explanation available.")

    # Display download button outside the form
    if 'single_inference_results' in st.session_state:
        results = st.session_state.single_inference_results
        results_df = pd.DataFrame({
            'Fraud_Status': [results['fraud_status']],
            'Fraud_Probability (%)': [results['fraud_prob']],
            'Rule_Based_Result': [results['rule_result']],
            'Triggered_Rules': [', '.join(results['triggered_rules'])],
            'SHAP_Summary': [results['shap_summary']]
        })
        csv = results_df.to_csv(index=False)
        st.download_button(
            label="📥 Export Prediction",
            data=csv,
            file_name="single_inference_results.csv",
            mime="text/csv",
            key="export_single_inference",
            help="Download single inference results as CSV"
        )

def render_inference(pipeline):
    if not pipeline.models_loaded:
        st.warning("⚠️ Please load models first.")
        return
    if not pipeline.preprocessing_done:
        st.warning("⚠️ Please run preprocessing first.")
        return
    
    st.info("🔎 Run inference on test data to detect potential fraud")
    
    with st.form("inference_form"):
        st.markdown("### Inference Settings")
        col1, col2 = st.columns(2)
        with col1:
            sample_size = st.number_input(
                "Number of Transactions to Analyze",
                min_value=1,
                max_value=1000,
                value=100,
                step=10,
                help="Select how many transactions to process from the test set"
            )
        with col2:
            threshold = st.slider(
                "Fraud Probability Threshold (%)",
                0.0, 100.0, 75.0,
                help="Set the threshold for classifying a transaction as fraud"
            )
        
        run_inference = st.form_submit_button("🚀 Run Inference", type="primary")
        
        if run_inference:
            with st.spinner("Running inference..."):
                try:
                    result_df = InferenceModule.run_inference_mode(pipeline, pipeline.df)
                    if result_df is not None:
                        result_df_filtered = result_df[result_df['Fraud_Probability (%)'] >= threshold]
                        
                        st.session_state.inference_results = result_df_filtered
                        
                        st.markdown("---")
                        st.subheader("📊 Inference Results")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Transactions", f"{len(result_df):,}")
                        with col2:
                            fraud_count = len(result_df_filtered[result_df_filtered['Fraud_Status'] == 'Fraud'])
                            st.metric("Fraud Cases", f"{fraud_count:,}")
                        with col3:
                            warning_count = len(result_df_filtered[result_df_filtered['Fraud_Status'] == 'Warning'])
                            st.metric("Warnings", f"{warning_count:,}")
                        with col4:
                            st.metric("Flagged by Rules", f"{len(result_df_filtered[result_df_filtered['Rule_Based_Result'] == 'Flag']):,}")
                        
                        st.dataframe(
                            result_df_filtered,
                            use_container_width=True,
                            column_config={
                                "Fraud_Probability (%)": st.column_config.NumberColumn(format="%.1f"),
                                "Raw_Transaction_Data": st.column_config.TextColumn("Raw Data"),
                                "SHAP_Value_Summary": st.column_config.TextColumn("SHAP Summary"),
                                "SHAP_Details": st.column_config.TextColumn("SHAP Details")
                            }
                        )
                        
                        # Distribution of Fraud Status
                        fraud_counts = result_df_filtered['Fraud_Status'].value_counts()
                        fig = px.bar(
                            x=fraud_counts.index,
                            y=fraud_counts.values,
                            title="Fraud Status Distribution",
                            color=fraud_counts.index,
                            color_discrete_map={'Fraud': '#ef4444', 'Warning': '#f59e0b', 'No': '#10b981'}
                        )
                        fig.update_layout(xaxis_title="Fraud Status", yaxis_title="Count")
                        st.plotly_chart(fig, use_container_width=True)
                        
                except Exception as e:
                    st.error(f"❌ Inference failed: {e}")
                    logger.error(f"Inference failed: {e}")
    
    # Display download button outside the form
    if 'inference_results' in st.session_state:
        csv = st.session_state.inference_results.to_csv(index=False)
        st.download_button(
            label="📥 Export Inference Results",
            data=csv,
            file_name="inference_results.csv",
            mime="text/csv",
            key="export_inference",
            help="Download inference results as CSV"
        )

if __name__ == "__main__":
    main()