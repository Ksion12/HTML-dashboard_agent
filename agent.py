import pandas as pd
from jinja2 import Environment, FileSystemLoader
from pathlib import Path
import json


class UniversalDashboardAgent:
    def __init__(self, project_path='.'):
        self.project_path = Path(project_path)
        self.env = Environment(
            loader=FileSystemLoader(str(self.project_path / 'templates'))
        )
        self.schema = {}
        self.data = {}
        self.config = {}

    # ==================== АНАЛИЗ ДАННЫХ ====================

    def detect_schema(self, source_type, source_path):
        """Автоматически определяет структуру любого источника"""
        source_path = Path(source_path)
        schema = {
            'source_type': source_type,
            'source_path': str(source_path),
            'tables': {},
            'relationships': []
        }

        if source_type == 'excel':
            excel_file = pd.ExcelFile(source_path)
            for sheet in excel_file.sheet_names:
                df = pd.read_excel(excel_file, sheet_name=sheet)
                df = self._clean_df(df)
                schema['tables'][sheet] = self._describe_table(df)
                self.data[sheet] = df

        elif source_type == 'csv':
            df = pd.read_csv(source_path)
            df = self._clean_df(df)
            table_name = source_path.stem
            schema['tables'][table_name] = self._describe_table(df)
            self.data[table_name] = df

        self.schema = schema
        self._detect_relationships()
        self._suggest_metrics()
        return schema

    def _clean_df(self, df):
        """Очистка от Unnamed и пробелов"""
        df = df.loc[:, ~df.columns.str.contains('^Unnamed', na=False)]
        df.columns = df.columns.str.strip()
        return df

    def _describe_table(self, df):
        """Собирает информацию о таблице"""
        columns_info = {}
        for col in df.columns:
            col_info = {
                'dtype': str(df[col].dtype),
                'unique_count': int(df[col].nunique()),
                'null_count': int(df[col].isnull().sum()),
                'sample': [str(x) for x in df[col].dropna().head(3).tolist()]
            }
            columns_info[col] = col_info

        return {
            'columns': columns_info,
            'row_count': len(df),
            'column_names': list(df.columns)
        }

    def _detect_relationships(self):
        """Ищет связи между таблицами по совпадающим колонкам"""
        tables = list(self.schema['tables'].keys())
        relationships = []

        for i, t1 in enumerate(tables):
            for t2 in tables[i+1:]:
                cols1 = set(self.schema['tables'][t1]['columns'].keys())
                cols2 = set(self.schema['tables'][t2]['columns'].keys())
                common = cols1.intersection(cols2)

                for col in common:
                    # Если в одной таблице колонка — уникальный ключ
                    u1 = self.schema['tables'][t1]['columns'][col]['unique_count']
                    u2 = self.schema['tables'][t2]['columns'][col]['unique_count']
                    r1 = self.schema['tables'][t1]['row_count']
                    r2 = self.schema['tables'][t2]['row_count']

                    if u1 == r1 and u2 < r2:
                        relationships.append({
                            'from': t1, 'to': t2, 'key': col, 'type': 'one_to_many'
                        })
                    elif u2 == r2 and u1 < r1:
                        relationships.append({
                            'from': t2, 'to': t1, 'key': col, 'type': 'one_to_many'
                        })

        self.schema['relationships'] = relationships

    def _suggest_metrics(self):
        """Автоматически предлагает метрики по типам колонок"""
        metrics = {
            'kpi': [],
            'charts': [],
            'filters': []
        }
        
        # Счётчики для лимитов
        kpi_count = 0
        chart_count = 0
        filter_count = 0

        for table_name, table_info in self.schema['tables'].items():
            # Сначала соберём списки колонок по типам
            numeric_cols = []
            categorical_cols = []
            date_cols = []
            
            for col_name, col_info in table_info['columns'].items():
                dtype = col_info['dtype']
                unique = col_info['unique_count']
                
                # Определяем тип колонки
                if 'date' in dtype.lower() or 'datetime' in dtype.lower():
                    date_cols.append((col_name, col_info))
                elif ('int' in dtype or 'float' in dtype) and unique > 1:
                    numeric_cols.append((col_name, col_info))
                elif 'object' in dtype and 1 < unique < 30:
                    categorical_cols.append((col_name, col_info))

            # KPI по всем числовым колонкам
            for col_name, col_info in numeric_cols:
                if kpi_count >= 8:  # лимит KPI
                    break
                metrics['kpi'].append({
                    'title': f"Сумма {col_name}",
                    'table': table_name,
                    'column': col_name,
                    'agg': 'sum'
                })
                metrics['kpi'].append({
                    'title': f"Среднее {col_name}",
                    'table': table_name,
                    'column': col_name,
                    'agg': 'mean'
                })
                kpi_count += 2

            # Фильтры по всем категориальным
            for col_name, col_info in categorical_cols:
                if filter_count >= 6:
                    break
                metrics['filters'].append({
                    'label': col_name,
                    'table': table_name,
                    'column': col_name
                })
                filter_count += 1

            # Графики: даты × все числовые колонки
            for date_col, date_info in date_cols:
                for num_col, num_info in numeric_cols:
                    if chart_count >= 8:  # лимит графиков
                        break
                    metrics['charts'].append({
                        'type': 'line',
                        'title': f"{num_col} по времени",
                        'table': table_name,
                        'x': date_col,
                        'y': num_col,
                        'agg': 'sum'
                    })
                    chart_count += 1

            # Графики: категории × все числовые колонки
            for cat_col, cat_info in categorical_cols:
                if cat_info['unique_count'] >= 15:  # слишком много категорий
                    continue
                for num_col, num_info in numeric_cols:
                    if chart_count >= 8:
                        break
                    metrics['charts'].append({
                        'type': 'bar',
                        'title': f"{num_col} по {cat_col}",
                        'table': table_name,
                        'category': cat_col,
                        'value': num_col,
                        'agg': 'sum'
                    })
                    chart_count += 1

        self.config['metrics'] = metrics
    # ==================== РАСЧЁТ МЕТРИК ====================

    def calculate_all(self):
        """Считает все метрики из config"""
        results = {'kpi': {}, 'charts': {}, 'filters': {}}

        for kpi in self.config['metrics']['kpi']:
            df = self.data[kpi['table']]
            col = kpi['column']
            if col not in df.columns:
                continue
            val = df[col].sum() if kpi['agg'] == 'sum' else df[col].mean()
            results['kpi'][kpi['title']] = float(val)

        for chart in self.config['metrics']['charts']:
            df = self.data[chart['table']]
            if chart['type'] == 'line':
                df_copy = df.copy()
                df_copy[chart['x']] = pd.to_datetime(df_copy[chart['x']], errors='coerce')
                df_copy = df_copy.dropna(subset=[chart['x']])
                df_copy['period'] = df_copy[chart['x']].dt.to_period('M').astype(str)
                grouped = df_copy.groupby('period')[chart['y']].sum()
                results['charts'][chart['title']] = {
                    'type': 'line',
                    'labels': list(grouped.index),
                    'data': [float(v) for v in grouped.values]
                }
            else:
                grouped = df.groupby(chart['category'])[chart['value']].sum()
                results['charts'][chart['title']] = {
                    'type': chart['type'],
                    'labels': [str(k) for k in grouped.index],
                    'data': [float(v) for v in grouped.values]
                }

        for filt in self.config['metrics']['filters']:
            df = self.data[filt['table']]
            col = filt['column']
            if col in df.columns:
                results['filters'][filt['label']] = [
                    str(v) for v in df[col].dropna().unique()[:20]
                ]

        return results

    # ==================== ГЕНЕРАЦИЯ ====================

    def generate(self, source_type, source_path, output='output/dashboard.html'):
        """Полный цикл: анализ → расчёт → HTML"""
        print(f"🔍 Анализирую {source_type}: {source_path}")
        self.detect_schema(source_type, source_path)

        print(f"📊 Найдено таблиц: {len(self.schema['tables'])}")
        for name, info in self.schema['tables'].items():
            print(f"   • {name}: {info['row_count']} строк, "
                  f"{len(info['columns'])} колонок")

        if self.schema['relationships']:
            print(f"🔗 Связей: {len(self.schema['relationships'])}")

        print(f"📈 Предложено метрик: "
              f"{len(self.config['metrics']['kpi'])} KPI, "
              f"{len(self.config['metrics']['charts'])} графиков")

        print("⚙️ Считаю метрики...")
        metrics = self.calculate_all()

        print("🎨 Генерирую HTML...")
        template = self.env.get_template('universal_dashboard.html')
        html = template.render(
            config=self.config,
            metrics=metrics,
            schema_summary={
                'tables': len(self.schema['tables']),
                'relationships': len(self.schema['relationships']),
                'source': source_type
            }
        )

        output_path = self.project_path / output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding='utf-8')
        print(f"✅ Готово: {output_path}")
        return output_path


# ==================== ЗАПУСК ====================

if __name__ == '__main__':
    agent = UniversalDashboardAgent('.')

    # Попробуйте разные источники — раскомментируйте нужный:

    # Вариант 1: Excel с несколькими листами
    agent.generate('excel', 'data/sales.xlsx')

    # Вариант 2: CSV-файл
    # agent.generate('csv', 'data/employees.csv')
