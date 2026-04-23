import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# 1. Load the dataset
print("Loading data and training the model...")
df = pd.read_csv('Boston.csv')

# 2. Define Features (X) and Target (y)
# We only use the 13 core features. We explicitly exclude the target ('PRICE') 
# and the pre-existing prediction column ('Predicted Price(Approx.)') if it exists.
features = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
X = df[features]
y = df['PRICE']

# 3. Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Quick Model Evaluation (Optional but good practice)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"Model trained successfully! (Model Accuracy / R-squared on test data: {r2:.2f})")
print("-" * 50)

# ==========================================
# Interactive User Input for Prediction
# ==========================================

def get_user_input():
    print("\n--- Enter House Details for Price Prediction ---")
    print("Please enter numerical values for the following features:")
    
    user_data = []
    
    # Descriptions to help the user understand what to enter
    descriptions = {
        'CRIM': 'Per capita crime rate by town',
        'ZN': 'Proportion of residential land zoned for large lots (e.g., 18.0, 0.0)',
        'INDUS': 'Proportion of non-retail business acres per town',
        'CHAS': 'Charles River dummy variable (1 if bounds river; 0 otherwise)',
        'NOX': 'Nitric oxides concentration (parts per 10 million)',
        'RM': 'Average number of rooms per dwelling (e.g., 6.5)',
        'AGE': 'Proportion of owner-occupied units built prior to 1940',
        'DIS': 'Weighted distances to five Boston employment centres',
        'RAD': 'Index of accessibility to radial highways (e.g., 1 to 24)',
        'TAX': 'Full-value property-tax rate per $10,000',
        'PTRATIO': 'Pupil-teacher ratio by town',
        'B': 'Proportion of Black descent by town (e.g., 396.9)',
        'LSTAT': '% lower status of the population'
    }

    # Loop through each feature to get user input
    for feature in features:
        while True:
            try:
                value = float(input(f"{feature} ({descriptions[feature]}): "))
                user_data.append(value)
                break
            except ValueError:
                print("Invalid input! Please enter a valid number.")
                
    return np.array(user_data).reshape(1, -1)

# Run the interactive prediction loop
while True:
    # Get inputs from the user
    user_features = get_user_input()
    
    # Predict the price
    # The model returns an array, so we grab the first item [0]
    predicted_price = model.predict(user_features)[0]
    
    print("\n" + "="*40)
    # The original prices are usually in thousands (e.g., 24.0 means $24,000)
    print(f"💰 Predicted House Price: ${predicted_price * 1000:,.2f}")
    print("="*40 + "\n")
    
    # Ask if the user wants to predict another house
    again = input("Do you want to predict another house? (yes/no): ").strip().lower()
    if again not in ['y', 'yes']:
        print("Exiting prediction tool. Goodbye!")
        break