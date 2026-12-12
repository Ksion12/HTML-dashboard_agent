import pandas as pd

def analyze_data(df: pd.DataFrame) -> dict:
    result = {
        "kpis": [],
        "line_chart": None,
        "pie_chart": None
    }

    # 1. Анализ числовых колонок (KPI)
    numeric_cols = [
        col for col in df.select_dtypes(include=['number']).columns.tolist() 
        if not str(col).lower().endswith('id') and str(col).lower() != 'id'
    ]
    
    for col in numeric_cols[:3]:
        result["kpis"].append({
            "title": f"Сумма: {col}",
            "val": f"{df[col].sum():,.2f}" # Переименовали value в val для безопасности
        })
        result["kpis"].append({
            "title": f"Среднее: {col}",
            "val": f"{df[col].mean():,.2f}"
        })

    # 2. Анализ дат (Динамика)
    date_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if not date_cols:
        for col in df.columns:
            if 'date' in col.lower() or 'дата' in col.lower():
                try:
                    df[col] = pd.to_datetime(df[col])
                    date_cols.append(col)
                    break
                except:
                    pass

    if date_cols and numeric_cols:
        date_col = date_cols[0]
        num_col = numeric_cols[0]
        
        clean_df = df.dropna(subset=[date_col, num_col]).copy()
        
        if not clean_df.empty:
            clean_df['_period'] = clean_df[date_col].dt.strftime('%Y-%m')
            dynamics = clean_df.groupby('_period')[num_col].sum().reset_index()
            
            result["line_chart"] = {
                "title": f"Динамика {num_col} по месяцам",
                "labels": dynamics['_period'].tolist(),
                "data_points": [float(x) for x in dynamics[num_col].round(2).tolist()] # Переименовали!
            }

    # 3. Анализ категорий (Срезы)
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    valid_cat_col = None
    for col in cat_cols:
        if 1 < df[col].nunique() <= 10:
            valid_cat_col = col
            break

    if valid_cat_col:
        slices = df[valid_cat_col].value_counts().reset_index()
        slices.columns = ['category', 'count']
        
        result["pie_chart"] = {
            "title": f"Распределение по: {valid_cat_col}",
            "labels": slices['category'].astype(str).tolist(),
            "data_points": [int(x) for x in slices['count'].tolist()] # Переименовали!
        }

    return result