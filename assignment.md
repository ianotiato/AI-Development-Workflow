## Part 1: Short Answer Questions (30 points)

### 1. Problem Definition (6 points)

**Hypothetical Problem:** "Predicting Student Dropout Rates in Online Education"

**Objectives:**

1. Identify at-risk students early for intervention
2. Understand key factors contributing to dropout rates
3. Provide personalized learning path recommendations

**Stakeholders:**

1. Educational Institution Administrators
2. Students and Parents

**KPI:** Early Intervention Success Rate - Percentage of identified at-risk students who complete the course after intervention.

### 2. Data Collection & Preprocessing (8 points)

**Data Sources:**

1. Learning Management System (LMS) logs - student engagement data
2. Student demographic and academic history records

**Potential Bias:** Geographic bias if data primarily comes from specific regions, underrepresenting diverse learning styles and cultural backgrounds.

**Preprocessing Steps:**

1. Handle missing data using median imputation for numerical features and mode for categorical
2. Normalize engagement metrics using Min-Max scaling
3. Encode categorical variables (course type, demographic categories) using one-hot encoding

### 3. Model Development (8 points)

**Model Choice:** Gradient Boosting Machine (XGBoost)

**Justification:**

- Handles mixed data types well
- Provides good performance with medium-sized datasets
- Offers feature importance for interpretability
- Robust to outliers

**Data Splitting:**

- Training: 70% (model training)
- Validation: 15% (hyperparameter tuning)
- Test: 15% (final evaluation)

**Hyperparameters to Tune:**

1. `learning_rate` - Controls contribution of each tree, affects convergence
2. `max_depth` - Controls model complexity, helps prevent overfitting

### 4. Evaluation & Deployment (8 points)

**Evaluation Metrics:**

1. **F1-Score** - Important for imbalanced datasets (few dropouts vs many completions)
2. **AUC-ROC** - Measures overall ranking capability across thresholds

**Concept Drift:** When statistical properties of target variable change over time. Monitor using:

- Periodic model performance evaluation on recent data
- Statistical tests on feature distributions
- Monitoring prediction distribution shifts

**Technical Challenge:** Scalability - handling increasing student data volume. Solution: Implement batch processing and model serving infrastructure.

## Part 2: Case Study Application (40 points)

### 1. Problem Scope (5 points)

**Problem:** Predict patient readmission risk within 30 days of discharge.

**Objectives:**

- Reduce preventable readmissions
- Optimize resource allocation for high-risk patients
- Improve patient outcomes through targeted interventions

**Stakeholders:**

- Hospital administrators and clinical staff
- Patients and insurance providers
- Healthcare regulators

### 2. Data Strategy (10 points)

**Data Sources:**

- Electronic Health Records (EHRs)
- Patient demographics and socioeconomic data
- Previous hospitalization records
- Medication and treatment history

**Ethical Concerns:**

1. **Patient Privacy:** Handling sensitive health information requires strict access controls and anonymization
2. **Algorithmic Fairness:** Ensuring model doesn't discriminate based on race, gender, or socioeconomic status

**Preprocessing Pipeline:**

1. Data cleaning: Handle missing values, remove duplicates
2. Feature engineering: Create length-of-stay categories, comorbidity scores
3. Encoding: One-hot encode categorical variables (diagnosis codes, etc.)
4. Normalization: Scale numerical features (age, lab values)

### 3. Model Development (10 points)

**Model Selection:** Random Forest Classifier

**Justification:**

- Handles mixed data types common in healthcare
- Provides feature importance for clinical interpretability
- Robust to outliers and missing values
- Good performance on tabular data

Actual/Predicted | Readmitted | Not Readmitted
Readmitted | 45 (TP) | 15 (FN)
Not Readmitted | 20 (FP) | 420 (TN)

**Calculations:**

- Precision = TP / (TP + FP) = 45 / (45 + 20) = 0.692
- Recall = TP / (TP + FN) = 45 / (45 + 15) = 0.75

### 4. Deployment (10 points)

**Integration Steps:**

1. Develop REST API for model predictions
2. Integrate with hospital's EHR system
3. Implement real-time prediction on discharge events
4. Create dashboard for healthcare providers

**HIPAA Compliance:**

- Data encryption in transit and at rest
- Strict access controls and audit trails
- Regular security assessments
- Data anonymization for model training

### 5. Optimization (5 points)

**Overfitting Mitigation:** Implement stratified k-fold cross-validation during training and use early stopping based on validation performance.

## Part 3: Critical Thinking (20 points)

### 1. Ethics & Bias (10 points)

**Impact of Biased Data:**
Biased training data could lead to systematic under-prediction of readmission risk for minority groups, exacerbating healthcare disparities and missing opportunities for intervention.

**Mitigation Strategy:**
Implement fairness-aware machine learning techniques, including:

- Pre-processing: Reweighting training instances
- In-processing: Add fairness constraints to loss function
- Post-processing: Adjust decision thresholds by demographic group

### 2. Trade-offs (10 points)

**Interpretability vs Accuracy:**
In healthcare, interpretability is crucial for clinical adoption. While complex models may offer slightly better accuracy, simpler models like logistic regression or decision trees provide transparency that helps clinicians trust and act on predictions.

**Resource Constraints Impact:**
Limited computational resources would favor:

- Simpler models (logistic regression over neural networks)
- Feature selection to reduce dimensionality
- Batch processing instead of real-time predictions

## Part 4: Reflection & Workflow Diagram (10 points)

### 1. Reflection (5 points)

**Most Challenging Part:** Ethical considerations and bias mitigation presented the greatest challenge. Balancing model performance with fairness requirements requires careful trade-off analysis and continuous monitoring.

**Improvements with More Resources:**

- Conduct more extensive data collection across diverse populations
- Implement more sophisticated bias detection frameworks
- Develop comprehensive model monitoring and retraining pipelines
- Conduct clinical trials to validate real-world impact

### 2. Workflow Diagram (5 points)

AI Development Workflow:
[Problem Definition] → [Data Collection] → [Data Preprocessing]
↓
[Model Development] → [Model Evaluation] → [Model Deployment]
↓
[Monitoring & Maintenance] → [Feedback Loop]

Confusion Matrix (Hypothetical):

Each stage includes:

- Validation checkpoints
- Documentation requirements
- Stakeholder review points
