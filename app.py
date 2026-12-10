import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

st.set_page_config(page_title="AI Data Analyst Assistant", page_icon="📊", layout="wide")

NUMERIC_COLS = ["Rank", "Year", "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]
SALES_COLS = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names and convert known numeric fields."""
    data = df.copy()
    data.columns = [str(c).strip() for c in data.columns]
    for col in data.columns:
        if col in NUMERIC_COLS:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def detect_sales_column(df: pd.DataFrame) -> str | None:
    for col in ["Global_Sales", "Revenue", "Sales", "Amount"]:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def auto_eda(df: pd.DataFrame) -> dict:
    """Return programmatically calculated EDA metrics."""
    missing = df.isna().sum().sort_values(ascending=False)
    numeric = df.select_dtypes(include=np.number)
    categorical = df.select_dtypes(exclude=np.number)
    outliers = {}
    for col in numeric.columns:
        s = numeric[col].dropna()
        if len(s) >= 4:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            count = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            outliers[col] = count
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicates": int(df.duplicated().sum()),
        "missing": missing[missing > 0],
        "numeric": numeric,
        "categorical": categorical,
        "outliers": pd.Series(outliers).sort_values(ascending=False),
        "describe": numeric.describe().T if len(numeric.columns) else pd.DataFrame(),
    }


def generate_hypotheses(df: pd.DataFrame) -> list[str]:
    """Create data-backed hypotheses for common sales datasets."""
    hypotheses = []
    sales_col = detect_sales_column(df)

    if sales_col:
        for col in df.select_dtypes(exclude=np.number).columns:
            groups = df.groupby(col, dropna=True)[sales_col].agg(["mean", "sum", "count"])
            groups = groups[groups["count"] >= max(5, int(len(df) * 0.001))]
            if len(groups) >= 2:
                best = groups["mean"].idxmax()
                worst = groups["mean"].idxmin()
                best_val = groups.loc[best, "mean"]
                worst_val = groups.loc[worst, "mean"]
                if pd.notna(best_val) and pd.notna(worst_val):
                    hypotheses.append(
                        f"Варто перевірити вплив категорії «{col}»: середнє значення {sales_col} "
                        f"для «{best}» становить {best_val:.2f}, а для «{worst}» — {worst_val:.2f}."
                    )
        if "Year" in df.columns:
            yearly = df.dropna(subset=["Year"]).groupby("Year")[sales_col].sum().sort_index()
            if len(yearly) >= 3:
                changes = yearly.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                if len(changes):
                    year = changes.idxmin()
                    hypotheses.append(
                        f"Потрібно дослідити падіння продажів у {int(year)} році: "
                        f"річна зміна склала {changes.loc[year] * 100:.1f}%."
                    )
        if "Publisher" in df.columns:
            top = df.groupby("Publisher")[sales_col].sum().sort_values(ascending=False).head(5)
            if len(top):
                hypotheses.append(
                    f"Перевірте концентрацію результату: п'ять найбільших видавців разом "
                    f"мають {top.sum():.2f} із {df[sales_col].sum():.2f} одиниць {sales_col}."
                )

    if not hypotheses:
        hypotheses.append("У датасеті не знайдено стандартної числової метрики продажів. "
                          "Перевірте числові колонки та визначте цільову метрику.")
    return hypotheses[:10]


def natural_language_query(df: pd.DataFrame, question: str):
    """Small, transparent NL-to-Pandas router for common analytical questions."""
    q = question.lower()
    sales_col = detect_sales_column(df)
    category_cols = [c for c in df.select_dtypes(exclude=np.number).columns]
    group_col = None

    if any(word in q for word in ["жанр", "genre"]):
        group_col = "Genre" if "Genre" in df.columns else None
    elif any(word in q for word in ["платформ", "platform"]):
        group_col = "Platform" if "Platform" in df.columns else None
    elif any(word in q for word in ["видав", "publisher"]):
        group_col = "Publisher" if "Publisher" in df.columns else None
    elif any(word in q for word in ["країн", "country", "регіон"]):
        group_col = "Region" if "Region" in df.columns else None
    elif category_cols:
        group_col = category_cols[0]

    n_match = re.search(r"\b(\d{1,2})\b", q)
    limit = int(n_match.group(1)) if n_match else 10
    limit = max(1, min(limit, 50))

    if group_col and sales_col and any(w in q for w in ["топ", "найбільш", "найкращ", "top", "best"]):
        result = df.groupby(group_col, dropna=True)[sales_col].sum().sort_values(ascending=False).head(limit).reset_index()
        code = (f"result = df.groupby('{group_col}')['{sales_col}'].sum()"
                f".sort_values(ascending=False).head({limit}).reset_index()")
        return code, result

    if "Year" in df.columns and sales_col and any(w in q for w in ["рік", "рок", "year", "динамік", "динаміка"]):
        result = df.dropna(subset=["Year"]).groupby("Year")[sales_col].sum().sort_index().reset_index()
        code = f"result = df.dropna(subset=['Year']).groupby('Year')['{sales_col}'].sum().sort_index().reset_index()"
        return code, result

    if sales_col and any(w in q for w in ["середн", "average", "mean"]):
        value = float(df[sales_col].mean())
        code = f"result = df['{sales_col}'].mean()"
        return code, pd.DataFrame({"Показник": [f"Середнє {sales_col}"], "Значення": [value]})

    if sales_col and any(w in q for w in ["загальн", "сума", "total", "sum", "вируч"]):
        value = float(df[sales_col].sum())
        code = f"result = df['{sales_col}'].sum()"
        return code, pd.DataFrame({"Показник": [f"Сума {sales_col}"], "Значення": [value]})

    return ("# Запит не розпізнано автоматично. Спробуйте: "
            "'Топ-10 жанрів за продажами', 'Продажі за роками' або 'Яка сума продажів?'",
            pd.DataFrame())


def explain_anomalies(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    sales_col = detect_sales_column(df)
    if not sales_col or "Year" not in df.columns:
        return "Для пошуку аномалій потрібні числова метрика продажів і колонка Year.", pd.DataFrame()
    yearly = df.dropna(subset=["Year"]).groupby("Year")[sales_col].sum().sort_index().reset_index()
    yearly["Зміна, %"] = yearly[sales_col].pct_change() * 100
    valid = yearly.dropna(subset=["Зміна, %"])
    if valid.empty:
        return "Недостатньо періодів для порівняння.", yearly
    worst = valid.loc[valid["Зміна, %"].idxmin()]
    best = valid.loc[valid["Зміна, %"].idxmax()]
    message = (
        f"Найбільше падіння зафіксовано у {int(worst['Year'])} році "
        f"({worst['Зміна, %']:.1f}%). Найбільше зростання — у {int(best['Year'])} році "
        f"({best['Зміна, %']:.1f}%). Це сигнал для додаткової перевірки складу релізів, "
        f"платформ і видавців у відповідні роки; сам по собі він не доводить причину."
    )
    return message, yearly


def executive_summary(df: pd.DataFrame) -> str:
    sales_col = detect_sales_column(df)
    lines = [f"Датасет містить {len(df):,} рядків і {len(df.columns)} колонок."]
    if sales_col:
        lines.append(f"Сумарне значення {sales_col}: {df[sales_col].sum():,.2f}; "
                     f"середнє: {df[sales_col].mean():.2f}.")
    missing = int(df.isna().sum().sum())
    lines.append(f"Пропущених значень: {missing:,}; повних дублікатів: {df.duplicated().sum():,}.")
    if "Genre" in df.columns and sales_col:
        top = df.groupby("Genre")[sales_col].sum().idxmax()
        lines.append(f"Найбільший сумарний результат серед жанрів має категорія «{top}».")
    if "Platform" in df.columns and sales_col:
        top_platform = df.groupby("Platform")[sales_col].sum().idxmax()
        lines.append(f"Лідер серед платформ за сумарним показником — {top_platform}.")
    lines.append("Рекомендація: перевірити якість даних, дослідити сегменти-лідери та окремо "
                 "проаналізувати періоди з різкими змінами показників.")
    return " ".join(lines)


def ai_interpretation(prompt: str, facts: str) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return None
    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": (
                    "Ти аналітичний асистент. Пояснюй лише наведені факти. "
                    "Не вигадуй чисел і причин. Якщо даних недостатньо, прямо скажи про це. "
                    "Відповідай українською, структуровано й стисло."
                )},
                {"role": "user", "content": f"{prompt}\n\nПеревірені програмою факти:\n{facts}"}
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"Не вдалося отримати відповідь від AI API: {exc}"


@st.cache_data
def load_sample():
    path = Path(__file__).parent / "vgsales.csv"
    return pd.read_csv(path)


st.title("📊 AI Data Analyst Assistant")
st.caption("Аналітичний асистент для дослідження CSV-даних. Числа розраховуються Pandas, AI використовується лише для текстових інтерпретацій.")

uploaded = st.sidebar.file_uploader("Завантажте власний CSV-файл", type=["csv"])
try:
    raw_df = pd.read_csv(uploaded) if uploaded else load_sample()
    df = clean_data(raw_df)
    st.sidebar.success("Завантажено власний файл." if uploaded else "Використовується демонстраційний датасет Video Game Sales.")
except Exception as exc:
    st.error(f"Не вдалося прочитати CSV: {exc}")
    st.stop()

st.sidebar.write(f"Розмір датасету: **{len(df):,} рядків × {len(df.columns)} колонок**")
tabs = st.tabs(["Огляд та EDA", "Гіпотези", "Запитання до даних", "Аномалії", "Executive Summary"])

with tabs[0]:
    st.subheader("Автоматичний EDA")
    eda = auto_eda(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Рядків", f"{eda['rows']:,}")
    c2.metric("Колонок", eda["columns"])
    c3.metric("Дублікатів", f"{eda['duplicates']:,}")
    c4.metric("Пропущених значень", f"{int(eda['missing'].sum()):,}")
    st.markdown("**Типи даних**")
    st.dataframe(pd.DataFrame({"Колонка": df.columns, "Тип": [str(x) for x in df.dtypes]}), use_container_width=True)
    st.markdown("**Пропущені значення**")
    st.dataframe(eda["missing"].rename("Кількість").to_frame(), use_container_width=True)
    st.markdown("**Описова статистика**")
    if not eda["describe"].empty:
        st.dataframe(eda["describe"], use_container_width=True)
    st.markdown("**Потенційні викиди (правило 1.5 × IQR)**")
    st.dataframe(eda["outliers"].rename("Кількість викидів").to_frame(), use_container_width=True)
    numeric_cols = list(eda["numeric"].columns)
    if numeric_cols:
        selected = st.selectbox("Оберіть числову змінну для розподілу", numeric_cols)
        st.plotly_chart(px.histogram(df, x=selected, title=f"Розподіл: {selected}"), use_container_width=True)
    facts = executive_summary(df)
    ai_text = ai_interpretation("Сформулюй коротку інтерпретацію результатів EDA.", facts)
    if ai_text:
        st.info(ai_text)
    else:
        st.caption("AI API не налаштовано: показано програмно сформовані результати без зовнішньої LLM.")

with tabs[1]:
    st.subheader("Генерація гіпотез")
    if st.button("Згенерувати гіпотези", key="hyp"):
        hypotheses = generate_hypotheses(df)
        for i, item in enumerate(hypotheses, 1):
            st.write(f"**{i}.** {item}")
        ai_text = ai_interpretation("Оціни ці гіпотези та запропонуй, як їх перевірити.", "\n".join(hypotheses))
        if ai_text:
            st.info(ai_text)
    else:
        st.write("Натисніть кнопку, щоб знайти закономірності та сформувати гіпотези на основі даних.")

with tabs[2]:
    st.subheader("Natural Language to Pandas")
    question = st.text_input("Поставте запитання", placeholder="Наприклад: Топ-10 жанрів за продажами")
    if st.button("Виконати запит", key="nlp"):
        code, result = natural_language_query(df, question)
        st.markdown("**Згенерована логіка Pandas (для перевірки):**")
        st.code(code, language="python")
        if not result.empty:
            st.dataframe(result, use_container_width=True)
        else:
            st.warning("Не вдалося побудувати результат. Спробуйте один із прикладів у підказці.")

with tabs[3]:
    st.subheader("Пояснення аномалій")
    explanation, yearly = explain_anomalies(df)
    st.write(explanation)
    if not yearly.empty:
        st.dataframe(yearly, use_container_width=True)
        sales_col = detect_sales_column(df)
        if sales_col:
            st.plotly_chart(px.line(yearly, x="Year", y=sales_col, markers=True,
                                    title=f"Динаміка {sales_col} за роками"), use_container_width=True)

with tabs[4]:
    st.subheader("Executive Summary")
    summary = executive_summary(df)
    st.write(summary)
    ai_text = ai_interpretation("Підготуй executive summary для керівника на основі фактів.", summary)
    if ai_text:
        st.info(ai_text)
    st.download_button("Завантажити summary у TXT", summary, file_name="executive_summary.txt")
