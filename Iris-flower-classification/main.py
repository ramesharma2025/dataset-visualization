import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import sys

def main():
    print("Initializing Machine Learning Model...")
    
    # 1. Load the Data
    try:
        # Make sure this matches your actual CSV file name
        df = pd.read_csv('Iris.csv') 
    except FileNotFoundError:
        print("\n[Error] CSV file not found. Please check the file name and path.")
        sys.exit()

    # 2. Data Preprocessing
    if 'Id' in df.columns:
        df = df.drop('Id', axis=1)

    # Explicitly define our feature columns to ensure consistency
    feature_columns = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
    
    # Check if the columns actually exist in the CSV to prevent crashes
    if not all(col in df.columns for col in feature_columns):
        print("\n[Error] Column names in CSV do not match the expected names.")
        sys.exit()

    X = df[feature_columns]
    y = df['Species']

    # 3. Feature Scaling
    scaler = StandardScaler()
    # We use fit_transform on the training data to establish the scaling rules
    X_scaled = scaler.fit_transform(X)

    # 4. Train the Model
    # We are training it on 100% of the dataset here so it has maximum 
    # knowledge for the real-world inputs you are about to give it.
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_scaled, y)
    
    print("Model trained successfully! Ready for input.")
    print("=" * 40)

    # 5. Interactive Terminal Loop
    while True:
        print("\nEnter flower measurements (in cm) to classify its species.")
        print("(Type 'quit' or 'q' at any prompt to exit)\n")
        
        try:
            # Gather user input from the terminal
            sepal_l_input = input("Sepal Length (cm): ")
            if sepal_l_input.lower() in ['q', 'quit']: break
            sepal_l = float(sepal_l_input)

            sepal_w_input = input("Sepal Width (cm): ")
            if sepal_w_input.lower() in ['q', 'quit']: break
            sepal_w = float(sepal_w_input)

            petal_l_input = input("Petal Length (cm): ")
            if petal_l_input.lower() in ['q', 'quit']: break
            petal_l = float(petal_l_input)

            petal_w_input = input("Petal Width (cm): ")
            if petal_w_input.lower() in ['q', 'quit']: break
            petal_w = float(petal_w_input)

        except ValueError:
            # If the user types a letter instead of a number, catch the error so it doesn't crash
            print("\n[!] Invalid input. Please enter numerical values only.")
            continue

        # 6. Process the User Input
        # We put the input into a DataFrame so the model recognizes the feature names
        user_data = pd.DataFrame([[sepal_l, sepal_w, petal_l, petal_w]], columns=feature_columns)
        
        # We MUST scale the user's input using the EXACT SAME rules the model was trained on
        # Notice we use .transform() here, NOT .fit_transform()
        user_data_scaled = scaler.transform(user_data)
        
        # 7. Make the Prediction!
        prediction = knn.predict(user_data_scaled)
        
        print("\n" + "-" * 40)
        print(f"🌟 Predicted Species: {prediction[0]} 🌟")
        print("-" * 40)

    print("\nExiting program. Goodbye!")

if __name__ == "__main__":
    main()