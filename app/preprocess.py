import pandas as pd

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df['avg_score'] = df.groupby('student_id')['score'].transform('mean')
    df['total_time'] = df.groupby('student_id')['time_spent'].transform('sum')
    df['target'] = df['completion_status']
    return df
