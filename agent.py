from jinja2 import Environment, FileSystemLoader
from skills.file_loader import load_and_merge_data
from skills.auto_analyzer import analyze_data
import os

def run_agent(file_path: str):
    print(f"🤖 Агент запущен. Анализ файла: {file_path}")
    
    try:
        # 1. Загрузка и объединение (навык file_loader)
        df = load_and_merge_data(file_path)
        print(f"✅ Данные загружены. Итоговая таблица: {df.shape[0]} строк, {df.shape[1]} колонок.")

        # 2. Предобработка и очистка
        print("🧹 Очистка данных (даты, числа, дубликаты, выбросы)...")
        df_clean = preprocess_data(df_raw)
        print(f"   После очистки: {df_clean.shape[0]} строк, {df_clean.shape[1]} колонок.")
        
        # 3. Универсальный анализ (навык auto_analyzer)
        print("🧠 Агент анализирует типы данных и строит метрики...")
        dashboard_data = analyze_data(df)
        
        # 4. Рендеринг HTML
        print("🎨 Генерация HTML-дашборда...")
        env = Environment(loader=FileSystemLoader("C:/Users/kseni/OneDrive/Desktop/Дизайн данных/dashboard_agent/templates"))
        template = env.get_template('dashboard.html')
        
        html_content = template.render(data=dashboard_data)
        
        # 5. Сохранение
        output_dir = "C:/Users/kseni/OneDrive/Desktop/Дизайн данных/dashboard_agent/output"  # Имя папки
        os.makedirs(output_dir, exist_ok=True) # Создаст папку, если её нет
            
        output_file = os.path.join(output_dir, 'universal_dashboard.html')
            
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
                
        print(f"🚀 Готово! Дашборд сохранен по пути: {output_file}")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")

if __name__ == "__main__":
    # Укажите путь к вашему CSV или Excel файлу
    run_agent("data/source_data.xlsx") 
