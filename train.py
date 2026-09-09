# src/train.py
from data_loader import load_epl_season
from features import add_rolling_averages
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

def run_pipeline():
    # 1. Load data
    raw_data = load_epl_season("2324")
    
    # 2. Extract rolling form features
    processed_data = add_rolling_averages(raw_data, window=5)
    
    # 3. Create Target (1 = Home Win, 0 = Away Win / Draw)
    processed_data['Home_Win'] = (processed_data['FTR'] == 'H').astype(int)
    
    # 4. Define Features (Clues)
    features = ['Home_RollGoals', 'Home_RollShots', 'Away_RollGoals', 'Away_RollShots']
    X = processed_data[features]
    y = processed_data['Home_Win']
    
    # 5. Train/Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 6. Train Decision Tree
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    
    # 7. Evaluate
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    
    print("\n--- MODEL RESULTS --- ")
    print(f"Overall Accuracy: {acc * 100:.1f}%")
    print("\n --- Confusion Matrix ---")
    print(matrix)
    
    
    # Calculate the win probabilities for the test set
    # predict_proba returns [prob_of_0, prob_of_1] for each match
    probabilities = model.predict_proba(X_test)
    
    print("\n --- UPCOMING MATCH PREDICTIONS WITH PROBABILITIES --- ")
    print(f"{'Home Team':<18} vs {'Away Team':<18} | {'Home Win Prob':<15} | {'Actual Result'}")
    print("-" * 75)
    
    # look at the first 10 matches in our test set
    test_indices = X_test.index[:10]
    for i, idx in enumerate(test_indices):
        home_team = processed_data.loc[idx, 'HomeTeam']
        away_team = processed_data.loc[idx, 'AwayTeam']
        actual_ftr = processed_data.loc[idx, 'FTR']
        
        # Grab the probability of a Home Win (index 1)
        home_win_probability = probabilities[i][1]
        
        print(f"{home_team:<18} vs {away_team:<18} | {home_win_probability * 100:>12.1f}% | {actual_ftr}")
        
    
    # Print out the Text-Based Rules of your tree
    from sklearn.tree import export_text
    
    print("\n --- DECISION TREE TEXT RULES --- ")
    tree_rules = export_text(model, feature_names=features)
    print(tree_rules)
    
    # Generate and Save the Visual Diagram
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree
    
    print("Generating and saving tree diagram to 'data_tree.png'...")
    plt.figure(figsize=(14, 8), dpi=300) # Makes the image high-resolution
    
    plot_tree(
        model, 
        feature_names=features, 
        class_names=['No Win', 'Home Win'], 
        filled=True,          # Colors the nodes based on certainty
        rounded=True,         # Makes the boxes look clean
        proportion=False      # Shows the actual number of match samples
    )
    
    # Save the file into your main project folder
    plt.savefig('data_tree.png', bbox_inches='tight')
    plt.close()
    print("Diagram saved successfully!")

if __name__ == "__main__":
    run_pipeline()
    