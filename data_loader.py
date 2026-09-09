# src/data_loader.py
import pandas as pd

def load_epl_season(season_code="2324"):
    """
    Downloads raw EPL data from football-data.co.uk.
    Example: season_code="2324" downloads the 2023/2024 season.
    """
    url = f"https://www.football-data.co.uk/mmz4281/{season_code}/E0.csv"
    print(f" Fetching season data from: {url}")
    
    try:
        df = pd.read_csv(url)
        # Keep only basic, necessary info
        cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'HS', 'AS', 'HST', 'AST']
        df = df[cols].dropna()
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
        return df.sort_values(by='Date')
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None