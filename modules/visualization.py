import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

def plot_histogram(df, column):
    fig = px.histogram(df, x=column, title=f"Histogram of {column}")
    return fig

def plot_bar(df, column):
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, 'count']
    fig = px.bar(counts, x=column, y='count', title=f"Value Counts for {column}")
    return fig

def plot_scatter(df, x_col, y_col, color_col=None):
    fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=f"{x_col} vs {y_col}")
    return fig

def plot_correlation_heatmap(df):
    numeric_df = df.select_dtypes(include='number')
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
    ax.set_title('Correlation Heatmap')
    fig.tight_layout()
    return fig

def plot_missing_values(df):
    missing = df.isnull().sum().reset_index()
    missing.columns = ['column', 'missing_count']
    fig = px.bar(missing, x='column', y='missing_count', title='Missing Values by Column')
    return fig