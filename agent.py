from jinja2 import Environment, FileSystemLoader
from skills.file_loader import load_and_merge_data
from skills.data_preprocessor import preprocess_data
from skills.auto_analyzer import analyze_data
from skills.business_analyst import load_brief, analyze_brief
import os

def run_agent(file_path: str, brief_path: str = 'instructions/brief.md'):
    print(f"🤖 Агент запущен. Файл: {file_path}")
    print(f"📝 ТЗ: {brief_path}")

    # 1. Загрузка
    print("📂 Загрузка данных...")
    df_raw = load_and_merge_data(file_path)

    # 2. Очистка
    print("🧹 Очистка данных...")
    df_clean = preprocess_data(df_raw)
    print(f"   Строк: {df_clean.shape[0]}, колонок: {df_clean.shape[1]}")

    # 3. Полный анализ (все метрики/графики)
    print("🧠 Расчёт всех метрик...")
    analysis = analyze_data(df_clean)

    # 4. Бизнес-аналитик: читает ТЗ и выбирает план
    print("📋 Анализ ТЗ...")
    brief_text = load_brief(brief_path)
    plan = analyze_brief(brief_text, analysis, df_clean.columns.tolist())

    print(f"   Выбрано KPI: {len(plan['kpis'])}")
    print(f"   Выбрано графиков: {len(plan['charts'])}")
    print(f"   Таблица: {'да' if plan['show_table'] else 'нет'}")
    print(f"   Фильтры: {'да' if plan['show_filters'] else 'нет'}")

    # 5. Рендер
    print("🎨 Рендеринг HTML...")
    env = Environment(loader=FileSystemLoader('templates'))
    template = env.get_template('dashboard.html')

    html = template.render(
        data=analysis,
        plan=plan,
    )

    out = 'output/universal_dashboard.html'
    with open(out, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"🚀 Готово: {out}")


if __name__ == "__main__":
    run_agent('data/unclean_sales_data_100.csv', 'instructions/Case/Analytics_task.md')

