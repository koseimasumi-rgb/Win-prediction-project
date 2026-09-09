# src/features.py
import pandas as pd

def add_rolling_averages(df, window=5):
    """
    Calculates rolling statistics (Goals & Shots on Target) for each team.
    Ensures calculations only look backwards to prevent data leakage!
    """
    df = df.copy()
    
    # We create a record of every performance (Home and Away)
    team_performances = []
    for idx, row in df.iterrows():
        team_performances.append({
            'Date': row['Date'], 'Team': row['HomeTeam'], 
            'Goals': row['FTHG'], 'Shots': row['HST']
        })
        team_performances.append({
            'Date': row['Date'], 'Team': row['AwayTeam'], 
            'Goals': row['FTAG'], 'Shots': row['AST']
        })
        
    perf_df = pd.DataFrame(team_performances).sort_values(by=['Team', 'Date'])
    
    # Calculate rolling metrics (shift(1) ensures we don't include the current game's stats!)
    perf_df['RollingGoals'] = perf_df.groupby('Team')['Goals'].transform(lambda x: x.shift(1).rolling(window).mean())
    perf_df['RollingShots'] = perf_df.groupby('Team')['Shots'].transform(lambda x: x.shift(1).rolling(window).mean())
    
    # Merge the calculated rolling averages back into our original Match DataFrame
    home_stats = perf_df[['Date', 'Team', 'RollingGoals', 'RollingShots']].rename(
        columns={'Team': 'HomeTeam', 'RollingGoals': 'Home_RollGoals', 'RollingShots': 'Home_RollShots'}
    )
    away_stats = perf_df[['Date', 'Team', 'RollingGoals', 'RollingShots']].rename(
        columns={'Team': 'AwayTeam', 'RollingGoals': 'Away_RollGoals', 'RollingShots': 'Away_RollShots'}
    )
    
    df = df.merge(home_stats, on=['Date', 'HomeTeam'])
    df = df.merge(away_stats, on=['Date', 'AwayTeam'])
    
    # Drop matches at the start of the season where we don't have enough history to calculate averages
    return df.dropna()