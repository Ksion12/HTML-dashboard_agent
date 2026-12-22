from jinja2 import Environment, FileSystemLoader
from skills.file_loader import load_and_merge_data      # Загрузка
from skills.data_preprocessor import preprocess_data    # Очистка
from skills.auto_analyzer import analyze_data           # Анализ и метрики
import os

def run_agent(file_path: str):
    print(f"🤖 Агент запущен. Анализ файла: {file_path}")
    
    try:
        # 1. ШАГ 1: Загрузка и объединение
        print("📂 Загрузка и объединение данных...")
        df_raw = load_and_merge_data(file_path)
        print(f"   Загружено: {df_raw.shape[0]} строк, {df_raw.shape[1]} колонок.")
        
        # 2. ШАГ 2: Предобработка и очистка
        print("🧹 Очистка данных (даты, числа, дубликаты, выбросы)...")
        df_clean = preprocess_data(df_raw)
        print(f"   После очистки: {df_clean.shape[0]} строк, {df_clean.shape[1]} колонок.")


        # 3. ШАГ 3: Автоматический анализ

        dashboard_data = analyze_data(df_clean)
        
        # 4. ШАГ 4: Рендеринг HTML
        print("🎨 Генерация HTML-дашборда...")
        env = Environment(loader=FileSystemLoader('templates'))
        template = env.get_template('dashboard.html')
        html_content = template.render(data=dashboard_data)
        
        # 5. ШАГ 5: Сохранение
        output_file = 'output/universal_dashboard.html'
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        print(f"🚀 Готово! Откройте файл: {output_file}")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")

if __name__ == "__main__":
    run_agent('data/unclean_sales_data_100.csv')

