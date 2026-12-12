import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Принимает 'сырой' DataFrame и выполняет:
    - Нормализацию текста
    - Парсинг дат и чисел
    - Создание производных признаков
    - Удаление дубликатов
    - Обработку выбросов (Winsorization)
    """
    df = df.copy() # Чтобы не менять исходный датафрейм

    # ==========================================
    # ЭТАП 1: ОЧИСТКА ТЕКСТА (Text Normalization)
    # ==========================================
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str)
        # Убираем переносы строк и лишние пробелы
        df[col] = df[col].str.replace(r'[\r\n]+', ' ', regex=True)
        df[col] = df[col].str.replace(r'\s+', ' ', regex=True)
        df[col] = df[col].str.strip()
        # Заменяем мусорные значения на реальные пропуски (NaN)
        df[col] = df[col].replace(['nan', 'None', '', ' ', '.', '-', 'null'], np.nan)

    # ==========================================
    # ЭТАП 2: ПАРСИНГ ДАТ И ЧИСЕЛ
    # ==========================================
    for col in df.columns:
        # 2.1 Очистка чисел, записанных как текст
        if df[col].dtype == 'object':
            cleaned = df[col].astype(str).str.replace(' ', '', regex=False)\
                                         .str.replace(',', '.', regex=False)\
                                         .str.replace(r'[^\d.-]', '', regex=True)
            
            converted = pd.to_numeric(cleaned, errors='coerce')
            # Если >70% значений стали числами — сохраняем как числовой тип
            if converted.notna().sum() > len(converted) * 0.7:
                df[col] = converted
                continue 

        # 2.2 Очистка дат
        if df[col].dtype == 'object':
            col_lower = str(col).lower()
            is_date_name = any(kw in col_lower for kw in ['date', 'дата', 'time', 'время', 'month', 'месяц'])
            
            if is_date_name:
                try:
                    # Пытаемся распарсить дату (поддержка разных форматов)
                    df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)
                except:
                    pass

    # ==========================================
    # ЭТАП 3: ПРОИЗВОДНЫЕ ПРИЗНАКИ (Feature Engineering)
    # ==========================================
    # Вычисляем разницу в днях между всеми найденными датами (как в ноутбуке)
    date_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    if len(date_cols) >= 2:
        for i in range(len(date_cols)):
            for j in range(i + 1, len(date_cols)):
                col1, col2 = date_cols[i], date_cols[j]
                diff_name = f"days_{col1}_to_{col2}"
                df[diff_name] = (df[col2] - df[col1]).dt.days

    # ==========================================
    # ЭТАП 4: ДУБЛИКАТЫ И ПРОПУСКИ
    # ==========================================
    df.drop_duplicates(inplace=True)
    df.dropna(how='all', inplace=True)

    # ==========================================
    # ЭТАП 5: ОБРАБОТКА ВЫБРОСОВ (Outliers)
    # ==========================================
    # Используем метод IQR (межквартильного размаха)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if 'id' in str(col).lower() or 'days_' in str(col):
            continue
            
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        if IQR > 0:
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            # "Обрезаем" выбросы, чтобы графики не ломались
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

    return df