import pandas as pd

def analyze_data(df: pd.DataFrame) -> dict:
    result = {
        "kpis": [],
        "line_chart": None,
        "pie_chart": None
    }
    # ---------- 1. Определение типов колонок ----------
    # Числовые (кроме ID)
    numeric_cols = [
        c for c in df.select_dtypes(include=['number']).columns.tolist()
        if not str(c).lower().endswith('id') and str(c).lower() != 'id'
    ]

    # Категориальные (2..10 уникальных значений)
    cat_col = None
    for col in df.select_dtypes(include=['object', 'category']).columns:
        if 1 < df[col].nunique() <= 10:
            cat_col = col
            break

    # Даты
    date_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if not date_cols:
        for col in df.columns:
            if any(kw in str(col).lower() for kw in ['date', 'дата', 'time', 'время']):
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    if df[col].notna().any():
                        date_cols.append(col)
                        break
                except Exception:
                    pass
    

    # ---------- 2. Блок KPI ----------
    # Базовый KPI: количество записей
    result["kpis"].append({"title": "Всего записей", "val": f"{len(df):,}"})

    # KPI по числовым колонкам
    for i, col in enumerate(numeric_cols[:3]):
        s = df[col].dropna()
        if s.empty:
            continue

        result["kpis"].append({"title": f"Сумма: {col}", "val": _fmt(s.sum())})
        result["kpis"].append({"title": f"Среднее: {col}", "val": _fmt(s.mean())})

        # Для первой (главной) метрики — расширенная статистика
        if i == 0:
            result["kpis"].append({"title": f"Мин: {col}", "val": _fmt(s.min())})
            result["kpis"].append({"title": f"Макс: {col}", "val": _fmt(s.max())})
            result["kpis"].append({"title": f"Медиана: {col}", "val": _fmt(s.median())})
            result["kpis"].append({"title": f"Ст. откл.: {col}", "val": _fmt(s.std())})

    # KPI по категориям (если есть категориальная и числовая колонки)
    if cat_col and numeric_cols:
        num_col = numeric_cols[0]
        agg = df.groupby(cat_col)[num_col].sum().sort_values(ascending=False)

        if not agg.empty:
            top_name = agg.index[0]
            top_value = agg.iloc[0]

            result["kpis"].append({
                "title": f"Топ «{cat_col}» по {num_col}",
                "val": f"{top_name} · {_fmt(top_value)}"
            })

            total = agg.sum()
            share = (top_value / total * 100) if total else 0
            result["kpis"].append({
                "title": f"Доля лидера ({top_name})",
                "val": f"{share:.1f}%"
            })

        result["kpis"].append({
            "title": f"Уникальных: {cat_col}",
            "val": f"{df[cat_col].nunique()}"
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
