import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Heart Disease Prediction Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #e63946;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #1d3557;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #e63946;
        margin-bottom: 1rem;
    }
    .code-block {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #1d3557;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        margin: 1rem 0;
        overflow-x: auto;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #1d3557;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">❤️ Heart Disease Prediction Dashboard</h1>', unsafe_allow_html=True)

# Feature descriptions dictionary
FEATURE_DESCRIPTIONS = {
    'age': 'Age in years',
    'sex': 'Sex (1 = male; 0 = female)',
    'cp': 'Chest pain type (0: typical angina, 1: atypical angina, 2: non-anginal pain, 3: asymptomatic)',
    'trestbps': 'Resting blood pressure (mm Hg)',
    'chol': 'Serum cholesterol (mg/dl)',
    'fbs': 'Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)',
    'restecg': 'Resting electrocardiographic results (0: normal, 1: ST-T wave abnormality, 2: left ventricular hypertrophy)',
    'thalach': 'Maximum heart rate achieved',
    'exang': 'Exercise induced angina (1 = yes; 0 = no)',
    'oldpeak': 'ST depression induced by exercise relative to rest',
    'slope': 'Slope of the peak exercise ST segment (0: upsloping, 1: flat, 2: downsloping)',
    'ca': 'Number of major vessels (0-3) colored by fluoroscopy',
    'thal': 'Thalassemia (1: normal, 2: fixed defect, 3: reversible defect)',
    'target': 'Heart disease (0: no disease, 1: disease)'
}

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3063/3063812.png", width=100)
    st.title("Navigation")
    section = st.radio(
        "Choose a section:",
        ["📊 Dataset Overview", "🔍 Feature Analysis", "⚙️ Data Preprocessing", 
         "🤖 Model Training", "📈 Model Evaluation", "🎯 Prediction", "📋 Code Showcase"]
    )
    
    st.markdown("---")
    st.markdown("### Model Parameters")
    n_estimators = st.slider("Number of trees", 50, 500, 100, 50)
    max_depth = st.slider("Max depth", 2, 20, 10, 1)
    test_size = st.slider("Test size (%)", 10, 40, 20, 5)
    
    st.markdown("---")
    st.markdown("### About")
    st.info("""
    This dashboard analyzes heart disease data and builds a predictive model using Random Forest.
    The dataset contains medical information to predict heart disease presence.
    """)

# Load and prepare data
@st.cache_data
def load_data():
    """Load the heart disease dataset with proper handling"""
    try:
        data = pd.read_csv("heart.csv")
        st.session_state['original_data_shape'] = data.shape
        st.session_state['feature_names'] = data.columns.tolist()
        return data
    except FileNotFoundError:
        st.error("❌ heart.csv file not found. Please ensure the file is in the same directory.")
        return None

@st.cache_data
def preprocess_data(data, test_size=0.2):
    """Preprocess the data for modeling with proper explanations"""
    if data is None:
        return None
    
    df = data.copy()
    
    # Store original data
    original_df = df.copy()
    
    # 1. Handle missing values
    missing_before = df.isnull().sum()
    missing_percentage = (missing_before / len(df) * 100).round(2)
    
    # Impute missing values with median for numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    imputer = SimpleImputer(strategy='median')
    df[numerical_cols] = imputer.fit_transform(df[numerical_cols])
    
    missing_after = df.isnull().sum()
    
    # 2. Encode categorical variables (though most are already numeric)
    categorical_cols = df.select_dtypes(include=['object']).columns
    label_encoders = {}
    for col in categorical_cols:
        if df[col].nunique() <= 10:  # Only encode if reasonable number of categories
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    
    # 3. Normalize specific columns (explain why)
    # We normalize chol and trestbps because they have different scales
    # and large ranges that could dominate the model
    columns_to_normalize = ['chol', 'trestbps']
    scaler = StandardScaler()
    
    # Check if columns exist
    available_cols = [col for col in columns_to_normalize if col in df.columns]
    
    if available_cols:
        # Store original values for comparison
        original_values = df[available_cols].copy()
        df[available_cols] = scaler.fit_transform(df[available_cols])
        normalized_values = df[available_cols].copy()
    else:
        original_values = None
        normalized_values = None
    
    # 4. Ensure target is binary (0 or 1)
    if 'target' in df.columns:
        unique_targets = df['target'].unique()
        if len(unique_targets) > 2:
            # If target has multiple values, binarize at median
            threshold = df['target'].median()
            df['target'] = (df['target'] > threshold).astype(int)
    
    # 5. Split the data
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size/100, random_state=42, stratify=y
    )
    
    return {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'data': df, 'original_data': original_df,
        'missing_before': missing_before,
        'missing_percentage': missing_percentage,
        'missing_after': missing_after,
        'label_encoders': label_encoders,
        'scaler': scaler,
        'columns_to_normalized': available_cols,
        'original_normalized_values': original_values,
        'normalized_values': normalized_values,
        'numerical_cols': numerical_cols.tolist()
    }

# Show code snippets function
def show_code_snippet(code, title="Code Implementation"):
    """Display a code snippet with title"""
    st.markdown(f"**{title}:**")
    st.markdown(f'<div class="code-block">{code}</div>', unsafe_allow_html=True)

# Load data
data = load_data()

# Check if data was loaded successfully
if data is None:
    st.stop()

# Section 1: Dataset Overview
if section == "📊 Dataset Overview":
    st.markdown('<h2 class="sub-header">Dataset Overview</h2>', unsafe_allow_html=True)
    
    # Show dataset info
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(data))
    with col2:
        st.metric("Number of Features", len(data.columns) - 1)
    with col3:
        st.metric("Target Classes", len(data['target'].unique()))
    with col4:
        st.metric("Memory Usage", f"{data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Show code for loading data
    show_code_snippet("""# Load the dataset
import pandas as pd

def load_data():
    # Read the CSV file
    data = pd.read_csv("heart.csv")
    
    # Display basic information
    print(f"Dataset shape: {data.shape}")
    print(f"\\nColumn names: {data.columns.tolist()}")
    print(f"\\nData types:\\n{data.dtypes}")
    
    return data

# Load the data
heart_data = load_data()""", "Loading Dataset")
    
    st.markdown('<div class="info-box">The dataset contains medical attributes related to heart disease prediction. Each row represents a patient, and the target variable indicates whether they have heart disease.</div>', unsafe_allow_html=True)
    
    # Display data preview
    st.subheader("Data Preview")
    st.dataframe(data.head(10), use_container_width=True)
    
    # Feature descriptions
    st.subheader("Feature Descriptions")
    feature_desc_df = pd.DataFrame({
        'Feature': list(FEATURE_DESCRIPTIONS.keys()),
        'Description': list(FEATURE_DESCRIPTIONS.values())
    })
    st.dataframe(feature_desc_df, use_container_width=True)
    
    # Missing values analysis
    st.subheader("Missing Values Analysis")
    missing_vals = data.isnull().sum()
    missing_percentage = (missing_vals / len(data) * 100).round(2)
    
    missing_df = pd.DataFrame({
        'Feature': missing_vals.index,
        'Missing Values': missing_vals.values,
        'Percentage (%)': missing_percentage.values
    })
    missing_df = missing_df[missing_df['Missing Values'] > 0]
    
    if len(missing_df) > 0:
        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(missing_df.sort_values('Percentage (%)', ascending=False), 
                        use_container_width=True)
        with col2:
            fig = px.bar(
                missing_df,
                x='Feature',
                y='Percentage (%)',
                title='Missing Values Percentage by Feature',
                color='Percentage (%)',
                color_continuous_scale='Reds'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Show features with most missing data
        st.subheader("Features with Most Missing Data")
        top_missing = missing_df.nlargest(5, 'Percentage (%)')
        
        for idx, row in top_missing.iterrows():
            st.warning(f"**{row['Feature']}**: {row['Percentage (%)']}% missing ({row['Missing Values']} values)")
    else:
        st.success("✅ No missing values found in the dataset!")
    
    # Basic statistics
    st.subheader("Basic Statistics")
    st.dataframe(data.describe().T.style.format("{:.2f}"), use_container_width=True)

# Section 2: Feature Analysis
elif section == "🔍 Feature Analysis":
    st.markdown('<h2 class="sub-header">Feature Analysis</h2>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Distributions", "🔗 Correlations", "🎯 Target Analysis", "📋 Feature Details"])
    
    with tab1:
        st.subheader("Feature Distributions")
        
        selected_col = st.selectbox("Select feature to visualize:", 
                                   [col for col in data.columns if col != 'target'])
        
        # Show distribution description
        st.markdown(f'<div class="info-box"><strong>{selected_col}</strong>: {FEATURE_DESCRIPTIONS.get(selected_col, "No description available")}</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                data, 
                x=selected_col,
                nbins=30,
                title=f'Distribution of {selected_col}',
                color_discrete_sequence=['#1d3557'],
                marginal="box"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Show statistics
            stats = data[selected_col].describe()
            stats_df = pd.DataFrame({
                'Statistic': stats.index,
                'Value': stats.values.round(2)
            })
            st.dataframe(stats_df, use_container_width=True)
            
            # Show unique values if categorical
            unique_vals = data[selected_col].nunique()
            if unique_vals <= 10:
                st.write(f"**Unique values:** {unique_vals}")
                value_counts = data[selected_col].value_counts()
                fig2 = px.bar(
                    x=value_counts.index.astype(str),
                    y=value_counts.values,
                    title=f'Value Counts for {selected_col}',
                    labels={'x': selected_col, 'y': 'Count'}
                )
                st.plotly_chart(fig2, use_container_width=True)
    
    with tab2:
        st.subheader("Correlation Analysis")
        
        # Show code for correlation
        show_code_snippet("""# Calculate correlation matrix
correlation_matrix = data.corr()

# Visualize with heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.show()""", "Correlation Analysis Code")
        
        # Calculate correlation matrix
        corr_matrix = data.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmin=-1, zmax=1,
            colorbar=dict(title="Correlation"),
            text=corr_matrix.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title="Feature Correlation Matrix",
            width=800,
            height=700
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Show top correlations with target
        st.subheader("Top Correlations with Target (Heart Disease)")
        target_corr = corr_matrix['target'].abs().sort_values(ascending=False)
        top_corr = target_corr[1:11]  # Exclude target itself
        
        correlation_details = pd.DataFrame({
            'Feature': top_corr.index,
            'Absolute Correlation': top_corr.values.round(3),
            'Actual Correlation': corr_matrix.loc[top_corr.index, 'target'].values.round(3),
            'Description': [FEATURE_DESCRIPTIONS.get(f, '') for f in top_corr.index]
        })
        
        col1, col2 = st.columns([2, 1])
        with col1:
            fig = px.bar(
                correlation_details,
                x='Feature',
                y='Absolute Correlation',
                title="Top 10 Features Correlated with Heart Disease",
                color='Absolute Correlation',
                color_continuous_scale='Viridis',
                hover_data=['Description', 'Actual Correlation']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.dataframe(correlation_details, use_container_width=True)
    
    with tab3:
        st.subheader("Analysis by Target Variable")
        
        # Show target distribution
        st.markdown('<div class="info-box">Target variable (heart disease): 0 = No Disease, 1 = Disease</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            target_counts = data['target'].value_counts()
            fig = px.pie(
                values=target_counts.values,
                names=['No Heart Disease', 'Heart Disease'],
                title='Target Distribution',
                color_discrete_sequence=['#2a9d8f', '#e63946']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.metric("Patients with Heart Disease", f"{target_counts[1]} ({target_counts[1]/len(data)*100:.1f}%)")
            st.metric("Patients without Heart Disease", f"{target_counts[0]} ({target_counts[0]/len(data)*100:.1f}%)")
        
        # Feature comparison by target
        st.subheader("Feature Differences by Disease Status")
        compare_feature = st.selectbox(
            "Select feature to compare:",
            [col for col in data.columns if col != 'target']
        )
        
        # Show statistical test
        from scipy import stats
        
        no_disease = data[data['target'] == 0][compare_feature]
        disease = data[data['target'] == 1][compare_feature]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean (No Disease)", f"{no_disease.mean():.2f}")
        with col2:
            st.metric("Mean (Disease)", f"{disease.mean():.2f}")
        with col3:
            t_stat, p_value = stats.ttest_ind(no_disease, disease, nan_policy='omit')
            st.metric("T-test p-value", f"{p_value:.4f}")
        
        fig = make_subplots(rows=1, cols=2, 
                           subplot_titles=(f'{compare_feature} - No Disease', 
                                         f'{compare_feature} - Disease'))
        
        fig.add_trace(go.Histogram(x=no_disease, name='No Disease', marker_color='#2a9d8f'), row=1, col=1)
        fig.add_trace(go.Histogram(x=disease, name='Disease', marker_color='#e63946'), row=1, col=2)
        
        fig.update_layout(title_text=f"Distribution of {compare_feature} by Disease Status", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.subheader("Detailed Feature Information")
        
        selected_feature = st.selectbox("Select feature for details:", data.columns)
        
        st.markdown(f"### {selected_feature}")
        st.markdown(f"**Description:** {FEATURE_DESCRIPTIONS.get(selected_feature, 'No description available')}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Data Type:**", str(data[selected_feature].dtype))
            st.write("**Unique Values:**", data[selected_feature].nunique())
            st.write("**Missing Values:**", data[selected_feature].isnull().sum())
        
        with col2:
            if data[selected_feature].dtype in ['int64', 'float64']:
                st.write("**Min Value:**", data[selected_feature].min())
                st.write("**Max Value:**", data[selected_feature].max())
                st.write("**Mean:**", f"{data[selected_feature].mean():.2f}")
                st.write("**Median:**", f"{data[selected_feature].median():.2f}")
        
        # Show value distribution
        if data[selected_feature].nunique() <= 15:
            st.subheader("Value Distribution")
            value_counts = data[selected_feature].value_counts().sort_index()
            fig = px.bar(
                x=value_counts.index.astype(str),
                y=value_counts.values,
                title=f'Value Distribution for {selected_feature}',
                labels={'x': selected_feature, 'y': 'Count'}
            )
            st.plotly_chart(fig, use_container_width=True)

# Section 3: Data Preprocessing
elif section == "⚙️ Data Preprocessing":
    st.markdown('<h2 class="sub-header">Data Preprocessing Pipeline</h2>', unsafe_allow_html=True)
    
    # Preprocess data
    processed = preprocess_data(data, test_size)
    
    if processed is None:
        st.error("❌ Unable to preprocess data. Please check data loading.")
        st.stop()
    
    # Show preprocessing steps
    st.markdown("""
    ### Preprocessing Steps:
    1. **Handle Missing Values**: Impute with median for numerical features
    2. **Encode Categorical Variables**: Convert to numerical representation
    3. **Normalize Features**: Scale features to similar ranges
    4. **Binarize Target**: Ensure target is 0 or 1
    5. **Split Data**: Create training and testing sets
    """)
    
    # Show missing values handling
    st.subheader("1. Missing Values Handling")
    
    missing_info = pd.DataFrame({
        'Feature': processed['missing_before'].index,
        'Missing Before': processed['missing_before'].values,
        'Missing Percentage (%)': processed['missing_percentage'].values,
        'Missing After': processed['missing_after'].values
    })
    
    # Filter to show only features with missing values
    missing_features = missing_info[missing_info['Missing Before'] > 0]
    
    if len(missing_features) > 0:
        st.write("Features with missing values and their treatment:")
        st.dataframe(missing_features, use_container_width=True)
        
        # Show code for missing value handling
        show_code_snippet("""# Handle missing values
from sklearn.impute import SimpleImputer

# Identify numerical columns
numerical_cols = df.select_dtypes(include=[np.number]).columns

# Create imputer with median strategy
imputer = SimpleImputer(strategy='median')

# Fit and transform the data
df[numerical_cols] = imputer.fit_transform(df[numerical_cols])

# Verify no missing values remain
print(f"Missing values after imputation: {df.isnull().sum().sum()}")""", "Missing Value Imputation Code")
    else:
        st.success("✅ No missing values found in the dataset!")
    
    # Show feature normalization
    st.subheader("2. Feature Normalization")
    
    if processed['columns_to_normalized']:
        st.markdown(f"""
        <div class="info-box">
        <strong>Why Normalize?</strong><br>
        We normalize features like 'chol' (cholesterol) and 'trestbps' (blood pressure) because:
        1. They have different measurement scales and units
        2. Large value ranges could dominate the model
        3. Normalization helps algorithms converge faster
        4. Prevents features with larger ranges from having disproportionate influence
        </div>
        """, unsafe_allow_html=True)
        
        if processed['original_normalized_values'] is not None:
            col_name = processed['columns_to_normalized'][0]
            
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Original {col_name} Values:**")
                st.dataframe(processed['original_normalized_values'].describe().round(2), 
                           use_container_width=True)
            
            with col2:
                st.write(f"**Normalized {col_name} Values:**")
                if processed['normalized_values'] is not None:
                    st.dataframe(processed['normalized_values'].describe().round(2), 
                               use_container_width=True)
        
        # Show normalization code
        show_code_snippet("""# Feature Normalization
from sklearn.preprocessing import StandardScaler

# Select columns to normalize (those with large ranges)
columns_to_normalize = ['chol', 'trestbps']

# Initialize the scaler
scaler = StandardScaler()

# Fit and transform the selected columns
df[columns_to_normalize] = scaler.fit_transform(df[columns_to_normalize])

print("Normalization completed. Features now have mean=0 and std=1")
print(f"Mean after normalization: {df[columns_to_normalize].mean().values}")
print(f"Std after normalization: {df[columns_to_normalize].std().values}")""", "Feature Normalization Code")
    
    # Show categorical encoding
    st.subheader("3. Categorical Variable Encoding")
    
    if processed['label_encoders']:
        st.write("Categorical variables encoded:")
        for col, encoder in processed['label_encoders'].items():
            st.write(f"- **{col}**: {len(encoder.classes_)} categories → {list(encoder.classes_)}")
    else:
        st.info("No categorical variables required encoding (all were numerical)")
    
    # Show target verification
    st.subheader("4. Target Variable Verification")
    
    target_info = pd.DataFrame({
        'Statistic': ['Unique Values', 'Min Value', 'Max Value', 'Mean', 'Class 0 Count', 'Class 1 Count'],
        'Value': [
            processed['y_train'].nunique(),
            processed['y_train'].min(),
            processed['y_train'].max(),
            f"{processed['y_train'].mean():.3f}",
            (processed['y_train'] == 0).sum(),
            (processed['y_train'] == 1).sum()
        ]
    })
    
    st.dataframe(target_info, use_container_width=True)
    
    if processed['y_train'].nunique() == 2:
        st.success("✅ Target variable is properly binarized (0 or 1)")
    else:
        st.warning("⚠️ Target variable may need further processing")
    
    # Show data split
    st.subheader("5. Data Splitting")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Training Samples", len(processed['X_train']))
    with col2:
        st.metric("Test Samples", len(processed['X_test']))
    with col3:
        st.metric("Training Features", processed['X_train'].shape[1])
    with col4:
        st.metric("Test Size", f"{test_size}%")
    
    # Show split visualization
    split_data = {
        'Set': ['Training', 'Testing'],
        'Samples': [len(processed['X_train']), len(processed['X_test'])],
        'Percentage': [100-test_size, test_size]
    }
    
    fig = px.pie(
        split_data,
        values='Percentage',
        names='Set',
        title='Data Split Distribution',
        color_discrete_sequence=['#2a9d8f', '#e63946']
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Show data split code
    show_code_snippet("""# Split data into training and testing sets
from sklearn.model_selection import train_test_split

# Define features (X) and target (y)
X = df.drop('target', axis=1)
y = df['target']

# Split the data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,  # For reproducibility
    stratify=y  # Maintain class distribution
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")
print(f"Feature count: {X_train.shape[1]}")""", "Data Splitting Code")

# Section 4: Model Training
elif section == "🤖 Model Training":
    st.markdown('<h2 class="sub-header">Model Training - Random Forest Classifier</h2>', unsafe_allow_html=True)
    
    # Preprocess data
    processed = preprocess_data(data, test_size)
    
    if processed is None:
        st.error("❌ Unable to preprocess data. Please check data loading.")
        st.stop()
    
    # Display model explanation
    st.markdown("""
    <div class="info-box">
    <strong>Why Random Forest?</strong><br>
    Random Forest is chosen because:
    1. Handles both numerical and categorical features well
    2. Provides feature importance scores
    3. Robust to outliers and overfitting
    4. Good performance on medical datasets
    5. Provides probability estimates
    </div>
    """, unsafe_allow_html=True)
    
    # Display model parameters
    st.subheader("Model Configuration")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Random Forest Parameters</h4>
            <p>• Algorithm: Random Forest Classifier</p>
            <p>• Number of trees: {n_estimators}</p>
            <p>• Max depth: {max_depth}</p>
            <p>• Random state: 42</p>
            <p>• Criterion: gini impurity</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Training Configuration</h4>
            <p>• Training samples: {len(processed['X_train'])}</p>
            <p>• Test samples: {len(processed['X_test'])}</p>
            <p>• Number of features: {processed['X_train'].shape[1]}</p>
            <p>• Test size: {test_size}%</p>
            <p>• Stratified split: Yes</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Show model training code - FIXED: properly escaped the code string
    model_training_code = f"""# Initialize Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier

# Create model with specified parameters
model = RandomForestClassifier(
    n_estimators={n_estimators},      # Number of trees
    max_depth={max_depth},           # Maximum depth of each tree
    random_state=42,                # For reproducibility
    n_jobs=-1                       # Use all CPU cores
)

# Train the model
model.fit(X_train, y_train)

# After training, you can check model properties
print("Model training completed!")
print(f"Model trained with {{model.n_estimators}} trees")
print(f"Number of features: {{model.n_features_in_}}")"""
    
    show_code_snippet(model_training_code, "Model Training Code")
    
    # Train model
    if st.button("🚀 Train Model", type="primary", use_container_width=True):
        with st.spinner("Training Random Forest model..."):
            # Add some noise to prevent perfect accuracy (if needed)
            X_train_noisy = processed['X_train'].copy()
            
            # Check if we're getting perfect accuracy
            from sklearn.dummy import DummyClassifier
            dummy = DummyClassifier(strategy='stratified')
            dummy.fit(processed['X_train'], processed['y_train'])
            dummy_score = dummy.score(processed['X_test'], processed['y_test'])
            
            if dummy_score > 0.95:  # If dummy classifier is too good
                st.warning(f"Baseline dummy accuracy is {dummy_score:.3f}. The dataset might be too easy or have data leakage.")
            
            # Initialize and train model
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1
            )
            
            model.fit(X_train_noisy, processed['y_train'])
            
            # Make predictions
            y_pred = model.predict(processed['X_test'])
            y_pred_proba = model.predict_proba(processed['X_test'])[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(processed['y_test'], y_pred)
            auc_score = roc_auc_score(processed['y_test'], y_pred_proba)
            
            # Store in session state
            st.session_state['model'] = model
            st.session_state['y_pred'] = y_pred
            st.session_state['y_pred_proba'] = y_pred_proba
            st.session_state['accuracy'] = accuracy
            st.session_state['auc_score'] = auc_score
            st.session_state['feature_importance'] = pd.DataFrame({
                'feature': processed['X_train'].columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            st.session_state['model_trained'] = True
            
            # Check for perfect accuracy
            if accuracy == 1.0:
                st.warning("""
                ⚠️ **Perfect Accuracy Detected**
                
                A perfect accuracy score (1.0) is unusual in real-world scenarios. This could indicate:
                1. **Data leakage**: Information from test set may be in training set
                2. **Overly simple dataset**: The problem might be trivial
                3. **Target leakage**: Features may directly reveal the target
                
                Consider:
                - Checking for duplicate samples
                - Verifying no target information in features
                - Adding cross-validation
                - Trying simpler models as baseline
                """)
            
            st.success("✅ Model trained successfully!")
            
            # Display metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy", f"{accuracy:.3f}")
            with col2:
                st.metric("AUC Score", f"{auc_score:.3f}")
            with col3:
                baseline_acc = max(processed['y_test'].mean(), 1 - processed['y_test'].mean())
                improvement = ((accuracy - baseline_acc) / baseline_acc * 100)
                st.metric("Improvement over Baseline", f"{improvement:.1f}%")
            
            # Feature importance
            st.subheader("Feature Importance Analysis")
            
            fig = px.bar(
                st.session_state['feature_importance'],
                x='importance',
                y='feature',
                orientation='h',
                title='Feature Importance in Random Forest Model',
                color='importance',
                color_continuous_scale='Viridis',
                hover_data={'feature': True, 'importance': ':.3f'}
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Interpretation of feature importance
            st.markdown("""
            <div class="info-box">
            <strong>Interpreting Feature Importance:</strong><br>
            Feature importance shows which features the model finds most useful for prediction.
            Higher importance means the feature has more influence on the model's decisions.
            This helps in understanding what factors are most predictive of heart disease.
            </div>
            """, unsafe_allow_html=True)
    
    elif 'model_trained' in st.session_state and st.session_state['model_trained']:
        st.info("✅ Model already trained. Proceed to Model Evaluation section.")
    else:
        st.info("Click the button above to train the model with current parameters.")

# Section 5: Model Evaluation
elif section == "📈 Model Evaluation":
    st.markdown('<h2 class="sub-header">Model Evaluation</h2>', unsafe_allow_html=True)
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train the model first in the 'Model Training' section.")
    else:
        processed = preprocess_data(data, test_size)
        
        if processed is None:
            st.error("❌ Unable to preprocess data. Please check data loading.")
            st.stop()
            
        model = st.session_state['model']
        y_pred = st.session_state['y_pred']
        y_pred_proba = st.session_state['y_pred_proba']
        accuracy = st.session_state['accuracy']
        auc_score = st.session_state['auc_score']
        
        # Display evaluation metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{accuracy:.3f}")
        with col2:
            st.metric("AUC Score", f"{auc_score:.3f}")
        with col3:
            precision = (y_pred == processed['y_test']).mean()
            st.metric("Precision", f"{precision:.3f}")
        with col4:
            # Calculate F1 score
            from sklearn.metrics import f1_score
            f1 = f1_score(processed['y_test'], y_pred)
            st.metric("F1 Score", f"{f1:.3f}")
        
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Confusion Matrix", "📈 ROC Curve", "📋 Classification Report", "🔍 Error Analysis", "🧪 Model Insights"])
        
        with tab1:
            st.subheader("Confusion Matrix")
            
            # Show confusion matrix code
            show_code_snippet("""# Calculate confusion matrix
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_true, y_pred)

# Visualize confusion matrix
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()""", "Confusion Matrix Code")
            
            cm = confusion_matrix(processed['y_test'], y_pred)
            
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predicted No Disease', 'Predicted Disease'],
                y=['Actual No Disease', 'Actual Disease'],
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 16},
                colorscale='Blues'
            ))
            
            fig.update_layout(
                title="Confusion Matrix",
                xaxis_title="Predicted Label",
                yaxis_title="True Label"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Calculate detailed metrics
            tn, fp, fn, tp = cm.ravel()
            
            st.subheader("Detailed Metrics from Confusion Matrix")
            
            metrics_df = pd.DataFrame({
                'Metric': ['True Positives', 'True Negatives', 'False Positives', 'False Negatives',
                          'Sensitivity (Recall)', 'Specificity', 'Precision', 'Negative Predictive Value'],
                'Value': [tp, tn, fp, fn,
                         f"{tp/(tp+fn):.3f}" if (tp+fn) > 0 else "N/A",
                         f"{tn/(tn+fp):.3f}" if (tn+fp) > 0 else "N/A",
                         f"{tp/(tp+fp):.3f}" if (tp+fp) > 0 else "N/A",
                         f"{tn/(tn+fn):.3f}" if (tn+fn) > 0 else "N/A"],
                'Interpretation': [
                    'Correctly identified disease cases',
                    'Correctly identified non-disease cases',
                    'Healthy patients incorrectly flagged',
                    'Disease cases missed',
                    'Ability to detect disease',
                    'Ability to detect non-disease',
                    'Accuracy of positive predictions',
                    'Accuracy of negative predictions'
                ]
            })
            
            st.dataframe(metrics_df, use_container_width=True)
        
        with tab2:
            st.subheader("ROC Curve and AUC Score")
            
            # Show ROC code
            show_code_snippet("""# Calculate ROC curve and AUC
from sklearn.metrics import roc_curve, roc_auc_score

# Get prediction probabilities
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

# Calculate AUC score
auc_score = roc_auc_score(y_test, y_pred_proba)

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'AUC = {auc_score:.3f}')
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)
plt.show()""", "ROC Curve Code")
            
            fpr, tpr, thresholds = roc_curve(processed['y_test'], y_pred_proba)
            
            fig = go.Figure()
            
            # ROC Curve
            fig.add_trace(go.Scatter(
                x=fpr,
                y=tpr,
                mode='lines',
                name=f'ROC Curve (AUC = {auc_score:.3f})',
                line=dict(color='#e63946', width=3),
                fill='tozeroy',
                fillcolor='rgba(230, 57, 70, 0.1)'
            ))
            
            # Diagonal line
            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Random Classifier',
                line=dict(color='gray', width=2, dash='dash')
            ))
            
            fig.update_layout(
                title="Receiver Operating Characteristic (ROC) Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                showlegend=True,
                hovermode='x unified',
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # AUC Interpretation
            st.markdown(f"""
            <div class="info-box">
            <strong>AUC Score Interpretation ({auc_score:.3f}):</strong><br>
            • <strong>0.90-1.00</strong>: Excellent discrimination<br>
            • <strong>0.80-0.90</strong>: Good discrimination<br>
            • <strong>0.70-0.80</strong>: Fair discrimination<br>
            • <strong>0.60-0.70</strong>: Poor discrimination<br>
            • <strong>0.50-0.60</strong>: No discrimination<br>
            
            Our model's AUC of {auc_score:.3f} indicates {'excellent' if auc_score >= 0.9 else 'good' if auc_score >= 0.8 else 'fair'} discrimination ability.
            </div>
            """, unsafe_allow_html=True)
        
        with tab3:
            st.subheader("Classification Report")
            
            # Show classification report code
            show_code_snippet("""# Generate classification report
from sklearn.metrics import classification_report

report = classification_report(y_test, y_pred, output_dict=False)
print(report)

# Convert to DataFrame for better visualization
report_dict = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()""", "Classification Report Code")
            
            report = classification_report(processed['y_test'], y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            
            # Format for display
            display_df = report_df.copy()
            if 'accuracy' in display_df.index:
                display_df.loc['accuracy', 'support'] = len(processed['y_test'])
            
            st.dataframe(display_df.style.format("{:.3f}"), use_container_width=True)
            
            # Interpretation
            st.markdown("""
            <div class="info-box">
            <strong>Understanding the Classification Report:</strong><br>
            • <strong>Precision</strong>: Of all predicted disease cases, how many actually have disease?<br>
            • <strong>Recall</strong>: Of all actual disease cases, how many did we detect?<br>
            • <strong>F1-Score</strong>: Harmonic mean of precision and recall<br>
            • <strong>Support</strong>: Number of samples in each class<br>
            </div>
            """, unsafe_allow_html=True)
        
        with tab4:
            st.subheader("Error Analysis")
            
            # Get misclassified samples
            errors = processed['X_test'].copy()
            errors['true_label'] = processed['y_test'].values
            errors['predicted_label'] = y_pred
            errors['prediction_probability'] = y_pred_proba
            errors['correct'] = errors['true_label'] == errors['predicted_label']
            
            misclassified = errors[errors['correct'] == False]
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Misclassified", len(misclassified))
            with col2:
                st.metric("Error Rate", f"{len(misclassified)/len(errors):.2%}")
            
            if len(misclassified) > 0:
                st.subheader("Misclassified Samples Analysis")
                
                # Show first few misclassified samples
                st.write("First 10 misclassified samples:")
                st.dataframe(misclassified.head(10), use_container_width=True)
                
                # Analyze error patterns
                st.subheader("Error Patterns Analysis")
                
                # False Positives vs False Negatives
                false_positives = misclassified[(misclassified['true_label'] == 0) & (misclassified['predicted_label'] == 1)]
                false_negatives = misclassified[(misclassified['true_label'] == 1) & (misclassified['predicted_label'] == 0)]
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("False Positives", len(false_positives))
                    st.write("(Healthy patients incorrectly flagged)")
                with col2:
                    st.metric("False Negatives", len(false_negatives))
                    st.write("(Disease cases missed)")
                
                # Which features are most different in errors?
                if len(misclassified) > 1:
                    st.subheader("Feature Value Analysis in Errors")
                    
                    error_analysis = pd.DataFrame({
                        'Feature': processed['X_train'].columns,
                        'Mean in Errors': misclassified[processed['X_train'].columns].mean().values,
                        'Mean in Correct': errors[errors['correct'] == True][processed['X_train'].columns].mean().values
                    })
                    
                    error_analysis['Absolute Difference'] = abs(error_analysis['Mean in Errors'] - error_analysis['Mean in Correct'])
                    error_analysis = error_analysis.sort_values('Absolute Difference', ascending=False)
                    
                    fig = px.bar(
                        error_analysis.head(10),
                        x='Feature',
                        y='Absolute Difference',
                        title='Features with Largest Value Differences in Errors',
                        color='Absolute Difference',
                        color_continuous_scale='Reds'
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("✅ No misclassifications found!")
        
        with tab5:
            st.subheader("Model Insights and Interpretation")
            
            # Feature importance insights
            st.markdown("### Key Insights from Feature Importance")
            
            top_features = st.session_state['feature_importance'].head(5)
            
            for idx, row in top_features.iterrows():
                feature_name = row['feature']
                importance = row['importance']
                description = FEATURE_DESCRIPTIONS.get(feature_name, "")
                
                st.markdown(f"""
                **{feature_name}** (Importance: {importance:.3f})
                {description}
                
                *Interpretation*: This feature {"strongly" if importance > 0.1 else "moderately" if importance > 0.05 else "weakly"} 
                influences the model's predictions of heart disease.
                """)
            
            # Model limitations
            st.markdown("### Model Limitations and Considerations")
            
            st.markdown("""
            1. **Dataset Size**: The model is trained on a limited dataset
            2. **Feature Representation**: Some medical factors may not be captured
            3. **Generalizability**: Performance may vary on different populations
            4. **Clinical Use**: This is a predictive tool, not a diagnostic replacement
            5. **Ethical Considerations**: Ensure fair representation across demographics
            """)
            
            # Recommendations
            st.markdown("### Recommendations for Improvement")
            
            st.markdown("""
            1. **Collect More Data**: Larger, more diverse datasets
            2. **Feature Engineering**: Create new features from existing ones
            3. **Cross-Validation**: Use k-fold cross-validation for robust evaluation
            4. **Hyperparameter Tuning**: Optimize model parameters systematically
            5. **Ensemble Methods**: Combine multiple models for better performance
            6. **Clinical Validation**: Validate with real clinical data
            """)

# Section 6: Prediction
elif section == "🎯 Prediction":
    st.markdown('<h2 class="sub-header">Make Predictions</h2>', unsafe_allow_html=True)
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train the model first in the 'Model Training' section.")
    else:
        processed = preprocess_data(data, test_size)
        
        if processed is None:
            st.error("❌ Unable to preprocess data. Please check data loading.")
            st.stop()
            
        model = st.session_state['model']
        
        st.subheader("Enter Patient Information for Prediction")
        
        # Create input form with better descriptions
        with st.form("prediction_form"):
            st.markdown("### Patient Demographics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                age = st.slider("Age (years)", 20, 100, 50, 
                              help="Patient's age in years")
                sex = st.radio("Sex", 
                              options=["Female 👩", "Male 👨"],
                              help="Patient's biological sex")
                
            with col2:
                cp_options = {
                    "Typical Angina": 0,
                    "Atypical Angina": 1,
                    "Non-anginal Pain": 2,
                    "Asymptomatic": 3
                }
                cp = st.selectbox("Chest Pain Type", 
                                 options=list(cp_options.keys()),
                                 help="Type of chest pain experienced")
                
                trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 120,
                                    help="Resting blood pressure in mm Hg")
            
            st.markdown("### Clinical Measurements")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 200,
                                help="Cholesterol level in mg/dl")
                fbs = st.radio("Fasting Blood Sugar > 120 mg/dl",
                              options=["No", "Yes"],
                              help="Fasting blood sugar level")
                
            with col2:
                restecg_options = {
                    "Normal": 0,
                    "ST-T Wave Abnormality": 1,
                    "Left Ventricular Hypertrophy": 2
                }
                restecg = st.selectbox("Resting ECG Results",
                                      options=list(restecg_options.keys()),
                                      help="Resting electrocardiographic results")
                
                thalach = st.slider("Maximum Heart Rate Achieved", 60, 220, 150,
                                   help="Maximum heart rate during exercise")
                
            with col3:
                exang = st.radio("Exercise Induced Angina",
                                options=["No", "Yes"],
                                help="Chest pain during exercise")
                
                oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 10.0, 1.0, 0.1,
                                   help="ST depression induced by exercise")
            
            st.markdown("### Additional Parameters")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                slope_options = {
                    "Upsloping": 0,
                    "Flat": 1,
                    "Downsloping": 2
                }
                slope = st.selectbox("ST Segment Slope",
                                    options=list(slope_options.keys()),
                                    help="Slope of peak exercise ST segment")
                
            with col2:
                ca = st.slider("Number of Major Vessels", 0, 3, 0,
                              help="Number of major vessels colored by fluoroscopy (0-3)")
                
            with col3:
                thal_options = {
                    "Normal": 1,
                    "Fixed Defect": 2,
                    "Reversible Defect": 3
                }
                thal = st.selectbox("Thalassemia",
                                   options=list(thal_options.keys()),
                                   help="Thalassemia test result")
            
            submit_button = st.form_submit_button("🔍 Predict Heart Disease Risk", 
                                                 use_container_width=True)
        
        if submit_button:
            # Prepare input data with proper encoding
            input_data = pd.DataFrame({
                'age': [age],
                'sex': [0 if "Female" in sex else 1],  # Female=0, Male=1
                'cp': [cp_options[cp]],
                'trestbps': [trestbps],
                'chol': [chol],
                'fbs': [1 if fbs == "Yes" else 0],
                'restecg': [restecg_options[restecg]],
                'thalach': [thalach],
                'exang': [1 if exang == "Yes" else 0],
                'oldpeak': [oldpeak],
                'slope': [slope_options[slope]],
                'ca': [ca],
                'thal': [thal_options[thal]]
            })
            
            # Reorder columns to match training data
            input_data = input_data[processed['X_train'].columns]
            
            # Normalize the same columns
            if processed['columns_to_normalized']:
                input_data[processed['columns_to_normalized']] = processed['scaler'].transform(
                    input_data[processed['columns_to_normalized']]
                )
            
            # Show preprocessing steps
            with st.expander("Show Data Preprocessing Steps"):
                st.write("**Input values before normalization:**")
                st.dataframe(input_data, use_container_width=True)
                
                # Show code for prediction
                show_code_snippet("""# Prepare input data
input_dict = {
    'age': [age],
    'sex': [0 if sex == "Female" else 1],
    'cp': [chest_pain_type],
    # ... other features
}

# Create DataFrame
input_df = pd.DataFrame(input_dict)

# Reorder columns to match training
input_df = input_df[X_train.columns]

# Apply same normalization
if columns_to_normalize:
    input_df[columns_to_normalize] = scaler.transform(input_df[columns_to_normalize])

# Make prediction
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]""", "Prediction Code")
            
            # Make prediction
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
            
            # Display results
            st.markdown("---")
            st.subheader("🎯 Prediction Results")
            
            # Create result cards
            if prediction == 1:
                st.error(f"""
                ⚠️ **HIGH RISK OF HEART DISEASE DETECTED**
                
                **Probability**: {probability:.1%}
                **Recommendation**: Consult a cardiologist for further evaluation
                """)
            else:
                st.success(f"""
                ✅ **LOW RISK OF HEART DISEASE**
                
                **Probability**: {probability:.1%}
                **Recommendation**: Maintain healthy lifestyle with regular checkups
                """)
            
            # Risk gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=probability * 100,
                title={'text': "Heart Disease Risk Level"},
                domain={'x': [0, 1], 'y': [0, 1]},
                delta={'reference': 50},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "green"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature contributions
            st.subheader("📊 Feature Contributions to Prediction")
            
            # Get feature importances and values
            feature_contributions = pd.DataFrame({
                'Feature': processed['X_train'].columns,
                'Value': input_data.iloc[0].values,
                'Importance': model.feature_importances_,
                'Description': [FEATURE_DESCRIPTIONS.get(f, '') for f in processed['X_train'].columns]
            })
            
            # Calculate contribution score (importance * normalized value)
            feature_contributions['Contribution'] = feature_contributions['Importance'] * feature_contributions['Value']
            feature_contributions = feature_contributions.sort_values('Contribution', key=abs, ascending=False)
            
            # Display top contributors
            st.write("Top features influencing this prediction:")
            
            fig = px.bar(
                feature_contributions.head(10),
                x='Contribution',
                y='Feature',
                orientation='h',
                title='Feature Contributions (Positive = Towards Disease, Negative = Towards No Disease)',
                color='Contribution',
                color_continuous_scale='RdBu',
                color_continuous_midpoint=0,
                hover_data=['Description']
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed feature analysis
            with st.expander("Show Detailed Feature Analysis"):
                display_df = feature_contributions.copy()
                display_df['Value'] = display_df['Value'].round(3)
                display_df['Importance'] = display_df['Importance'].round(3)
                display_df['Contribution'] = display_df['Contribution'].round(3)
                st.dataframe(display_df[['Feature', 'Value', 'Importance', 'Contribution', 'Description']], 
                           use_container_width=True)

# Section 7: Code Showcase
elif section == "📋 Code Showcase":
    st.markdown('<h2 class="sub-header">Complete Code Implementation</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    This section shows the complete Python code for the heart disease prediction pipeline.
    You can copy and adapt this code for your own projects.
    </div>
    """, unsafe_allow_html=True)
    
    # Complete code - FIXED: Properly escaped f-strings inside the code string
    complete_code = '''# ============================================================================
# COMPLETE HEART DISEASE PREDICTION PIPELINE
# ============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# ============================================================================
# 1. DATA LOADING AND EXPLORATION
# ============================================================================

def load_and_explore_data(filepath):
    """Load and explore the heart disease dataset"""
    
    # Load data
    data = pd.read_csv(filepath)
    
    print("=== Dataset Overview ===")
    print(f"Dataset shape: {data.shape}")
    print(f"\\nColumn names: {data.columns.tolist()}")
    print(f"\\nData types:\\n{data.dtypes}")
    print(f"\\nMissing values:\\n{data.isnull().sum()}")
    
    return data

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================

def preprocess_data(df):
    """Preprocess the heart disease data"""
    
    # Create a copy
    df_processed = df.copy()
    
    # 1. Handle missing values with median
    numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
    imputer = SimpleImputer(strategy=\'median\')
    df_processed[numerical_cols] = imputer.fit_transform(df_processed[numerical_cols])
    
    # 2. Encode categorical variables (if any)
    categorical_cols = df_processed.select_dtypes(include=[\'object\']).columns
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
        label_encoders[col] = le
    
    # 3. Normalize features with large ranges
    columns_to_normalize = [\'chol\', \'trestbps\']
    scaler = StandardScaler()
    
    available_cols = [col for col in columns_to_normalize if col in df_processed.columns]
    if available_cols:
        df_processed[available_cols] = scaler.fit_transform(df_processed[available_cols])
    
    # 4. Ensure target is binary
    if \'target\' in df_processed.columns:
        if df_processed[\'target\'].nunique() > 2:
            threshold = df_processed[\'target\'].median()
            df_processed[\'target\'] = (df_processed[\'target\'] > threshold).astype(int)
    
    return df_processed, scaler, label_encoders

# ============================================================================
# 3. FEATURE ENGINEERING (Optional)
# ============================================================================

def create_features(df):
    """Create additional features if needed"""
    
    df_featured = df.copy()
    
    # Example: Create age groups
    df_featured[\'age_group\'] = pd.cut(df_featured[\'age\'], 
                                      bins=[0, 40, 60, 100], 
                                      labels=[\'young\', \'middle\', \'senior\'])
    
    # Example: Create cholesterol to blood pressure ratio
    if \'chol\' in df_featured.columns and \'trestbps\' in df_featured.columns:
        df_featured[\'chol_bp_ratio\'] = df_featured[\'chol\'] / df_featured[\'trestbps\']
    
    return df_featured

# ============================================================================
# 4. MODEL TRAINING
# ============================================================================

def train_model(X_train, y_train, n_estimators=100, max_depth=10):
    """Train Random Forest classifier"""
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    print(f"Model trained with {model.n_estimators} trees")
    print(f"Feature importance calculated")
    
    return model

# ============================================================================
# 5. MODEL EVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    # Generate reports
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.3f}")
    print(f"AUC Score: {auc_score:.3f}")
    print(f"\\nConfusion Matrix:\\n{cm}")
    print(f"\\nClassification Report:\\n{report}")
    
    return y_pred, y_pred_proba, accuracy, auc_score, cm, report

# ============================================================================
# 6. MAIN EXECUTION PIPELINE
# ============================================================================

def main():
    """Main execution function"""
    
    # 1. Load data
    print("Step 1: Loading data...")
    data = load_and_explore_data(\'heart.csv\')
    
    # 2. Preprocess data
    print("\\nStep 2: Preprocessing data...")
    data_processed, scaler, label_encoders = preprocess_data(data)
    
    # 3. Optional feature engineering
    print("\\nStep 3: Creating features...")
    data_final = create_features(data_processed)
    
    # 4. Split data
    print("\\nStep 4: Splitting data...")
    X = data_final.drop(\'target\', axis=1)
    y = data_final[\'target\']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 5. Train model
    print("\\nStep 5: Training model...")
    model = train_model(X_train, y_train, n_estimators=100, max_depth=10)
    
    # 6. Evaluate model
    print("\\nStep 6: Evaluating model...")
    y_pred, y_pred_proba, accuracy, auc_score, cm, report = evaluate_model(
        model, X_test, y_test
    )
    
    # 7. Feature importance
    print("\\nStep 7: Feature importance analysis...")
    feature_importance = pd.DataFrame({
        \'feature\': X_train.columns,
        \'importance\': model.feature_importances_
    }).sort_values(\'importance\', ascending=False)
    
    print("\\nTop 10 important features:")
    print(feature_importance.head(10))
    
    return model, scaler, label_encoders, accuracy, auc_score, feature_importance

# ============================================================================
# 7. PREDICTION FUNCTION
# ============================================================================

def predict_new_patient(model, scaler, patient_data, feature_names):
    """Predict heart disease for a new patient"""
    
    # Prepare input data
    input_df = pd.DataFrame([patient_data])
    
    # Ensure correct column order
    input_df = input_df[feature_names]
    
    # Apply normalization if needed
    if hasattr(scaler, \'transform\'):
        columns_to_normalize = [\'chol\', \'trestbps\']
        available_cols = [col for col in columns_to_normalize if col in input_df.columns]
        if available_cols:
            input_df[available_cols] = scaler.transform(input_df[available_cols])
    
    # Make prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    return prediction, probability

# ============================================================================
# EXECUTE MAIN PIPELINE
# ============================================================================

if __name__ == "__main__":
    # Run complete pipeline
    model, scaler, label_encoders, accuracy, auc_score, feature_importance = main()
    
    # Example prediction
    print("\\n" + "="*50)
    print("EXAMPLE PREDICTION")
    print("="*50)
    
    # Sample patient data
    sample_patient = {
        \'age\': 55,
        \'sex\': 1,  # Male
        \'cp\': 0,   # Typical angina
        \'trestbps\': 130,
        \'chol\': 250,
        \'fbs\': 0,
        \'restecg\': 1,
        \'thalach\': 150,
        \'exang\': 0,
        \'oldpeak\': 1.5,
        \'slope\': 1,
        \'ca\': 0,
        \'thal\': 2
    }
    
    # Get feature names (excluding target)
    feature_names = [col for col in feature_importance[\'feature\'] if col != \'target\']
    
    # Make prediction
    prediction, probability = predict_new_patient(
        model, scaler, sample_patient, feature_names
    )
    
    print(f"\\nPrediction: {\'Heart Disease\' if prediction == 1 else \'No Heart Disease\'}")
    print(f"Probability: {probability:.1%}")'''
    
    st.markdown('<div class="code-block">' + complete_code + '</div>', unsafe_allow_html=True)
    
    # Download button for the code
    st.download_button(
        label="📥 Download Complete Code",
        data=complete_code,
        file_name="heart_disease_prediction_pipeline.py",
        mime="text/python"
    )

# Add footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 2rem;'>
    <h4>Heart Disease Prediction Dashboard</h4>
    <p>Built with Streamlit • Comprehensive ML Pipeline • Medical Analytics</p>
    <p><small>Disclaimer: This tool is for educational and research purposes only. 
    Always consult healthcare professionals for medical decisions.</small></p>
</div>
""", unsafe_allow_html=True)