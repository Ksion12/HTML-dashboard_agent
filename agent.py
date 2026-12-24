from jinja2 import Environment, FileSystemLoader
from skills.file_loader import load_and_merge_data
from skills.data_preprocessor import preprocess_data
from skills.auto_analyzer import analyze_data
from skills.business_analyst import load_brief, analyze_brief
from skills.designer import design as design_dashboard


def _apply_pre_filters(df, pre_filters):
    """Применяет [(col, op, value)] к DataFrame."""
    if not pre_filters:
        return df
    for flt in pre_filters:
        if not flt or len(flt) != 3:
            continue
        col, op, value = flt
        if col not in df.columns:
            continue
        try:
            if op == '>=':
                df = df[df[col] >= value]
            elif op == '>':
                df = df[df[col] > value]
            elif op == '<=':
                df = df[df[col] <= value]
            elif op == '<':
                df = df[df[col] < value]
            elif op == '==':
                df = df[df[col] == value]
            elif op == '!=':
                df = df[df[col] != value]
        except Exception as e:
            print(f"   [!] pre_filter пропущен ({col} {op} {value}): {e}")
    return df


def run_agent(file_path: str, brief_path: str = 'instructions/brief.md'):
    print(f"🤖 Агент запущен. Файл: {file_path}")
    print(f"📝 ТЗ: {brief_path}")

    # 1. Загрузка
    print("📂 Загрузка данных...")
    df_raw = load_and_merge_data(file_path)

    # 2. Очистка
    print("🧹 Очистка данных...")
    res = preprocess_data(df_raw)
    # На случай, если preprocess_data возвращает кортеж (df, report)
    if isinstance(res, tuple):
        df_clean = res[0]
    else:
        df_clean = res
    print(f"   Строк: {df_clean.shape[0]}, колонок: {df_clean.shape[1]}")

    # 3. Полный анализ → metrics / datasets / tables
    print("🧠 Расчёт всех метрик и датасетов...")
    analysis = analyze_data(df_clean)
    print(f"   Метрик: {len(analysis['metrics'])}, "
          f"датасетов: {len(analysis['datasets'])}, "
          f"таблиц: {len(analysis['tables'])}")

    # 4. Бизнес-аналитик: читает ТЗ и выбирает план
    print("📋 Анализ ТЗ...")
    brief_text = load_brief(brief_path)
    plan = analyze_brief(brief_text, analysis, df_clean.columns.tolist())
    print(f"   KPI: {len(plan.get('kpi_ids', []))}, "
          f"графиков: {len(plan.get('chart_specs', []))}, "
          f"таблиц-спецификаций: {len(plan.get('table_specs', []))}")
    print(f"   Полная таблица: {'да' if plan.get('show_full_table') else 'нет'}, "
          f"фильтры: {'да' if plan.get('show_filters') else 'нет'}")

    # 5. Применяем pre_filters (период и т.п.) и пересчитываем анализ
    pre_filters = plan.get('pre_filters', [])
    if pre_filters:
        print("🔎 Применение pre_filters...")
        df_clean = _apply_pre_filters(df_clean, pre_filters)
        print(f"   Строк после pre_filters: {df_clean.shape[0]}")
        analysis = analyze_data(df_clean)

    # 6. Дизайнер: единая палитра
    print("🎨 Подбор палитры...")
    palette = design_dashboard(analysis, plan)
    print(f"   Категорий в палитре: {len(palette.get('category_palette', {}))}")

    # 7. Рендер
    print("🎨 Рендеринг HTML...")
    env = Environment(loader=FileSystemLoader('templates'))
    template = env.get_template('dashboard.html')
    html = template.render(data=analysis, plan=plan, palette=palette)

    # 8. Сохранение
    out = 'universal_dashboard.html'
    with open(out, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"🚀 Готово: {out}")


if __name__ == "__main__":
    import sys
    file_path = sys.argv[1] if len(sys.argv) > 1 else 'unclean_sales_data_100.csv'
    brief_path = sys.argv[2] if len(sys.argv) > 2 else 'instructions/brief.md'
    run_agent(file_path, brief_path)
