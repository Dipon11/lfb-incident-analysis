
# utils.py
"""
Reusable utilities for plotting, statistics, and reporting.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import DARK_THEME, DPI, FONT_SIZE, FIGURE_SIZE, VERBOSE


def log(msg, level='INFO'):
    """Print with optional verbose control."""
    if VERBOSE:
        print(f"[{level}] {msg}")


def setup_plot_style():
    """Set dark/light theme globally."""
    if DARK_THEME:
        plt.style.use('dark_background')
        bg_color = '#0f1117'
        ax_color = '#1e2130'
        text_color = '#aaaaaa'
        spine_color = '#333'
    else:
        bg_color = 'white'
        ax_color = 'white'
        text_color = 'black'
        spine_color = 'black'
    return bg_color, ax_color, text_color, spine_color


def create_figure(title='', figsize=FIGURE_SIZE, rows=1, cols=1, suptitle_fontsize=14):
    """Create a styled figure with axes."""
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    bg_color, ax_color, text_color, spine_color = setup_plot_style()
    fig.patch.set_facecolor(bg_color)
    
    if rows * cols == 1:
        axes = np.array([axes])
    
    if isinstance(axes, np.ndarray):
        for ax in axes.flat:
            ax.set_facecolor(ax_color)
            for spine in ax.spines.values():
                spine.set_color(spine_color)
            ax.tick_params(colors=text_color)
    else:
        axes.set_facecolor(ax_color)
        for spine in axes.spines.values():
            spine.set_color(spine_color)
        axes.tick_params(colors=text_color)
    
    if title:
        fig.suptitle(title, fontsize=suptitle_fontsize, fontweight='bold',
                     color='white' if DARK_THEME else 'black')
    
    return fig, axes if rows * cols > 1 else axes[0]


def save_figure(fig, filename, output_dir=None, show=False):
    """Save figure with metadata."""
    import os
    if output_dir is None:
        from config import OUTPUT_DIR
        output_dir = OUTPUT_DIR
    
    os.makedirs(output_dir, exist_ok=True)
    path = f'{output_dir}{filename}.png'
    bg_color = '#0f1117' if DARK_THEME else 'white'
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor=bg_color)
    log(f"Saved: {path}")
    if not show:
        plt.close(fig)
    return path


def describe_numeric(df, cols=None):
    """Enhanced numeric summary."""
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns
    
    summary = df[cols].describe().T
    summary['skewness'] = df[cols].skew()
    summary['kurtosis'] = df[cols].kurtosis()
    summary['missing'] = df[cols].isnull().sum()
    summary['missing_%'] = (df[cols].isnull().sum() / len(df) * 100).round(2)
    return summary.round(3)


def outlier_bounds(series, multiplier=1.5):
    """Calculate IQR-based outlier bounds."""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - multiplier * IQR
    upper = Q3 + multiplier * IQR
    return lower, upper, Q1, Q3, IQR


def create_export_dataframe(df):
    """Create enriched dataframe for Power BI export."""
    df_export = df.copy()
    
    df_export['Year'] = df_export['DateOfCall'].dt.year
    df_export['Month'] = df_export['DateOfCall'].dt.month
    df_export['MonthName'] = df_export['DateOfCall'].dt.strftime('%b')
    df_export['Quarter'] = df_export['DateOfCall'].dt.quarter
    df_export['DayName'] = df_export['DateOfCall'].dt.day_name()
    df_export['IsWeekend'] = df_export['DateOfCall'].dt.dayofweek.isin([5, 6]).astype(int)
    df_export['WeekType'] = df_export['IsWeekend'].map({0: 'Weekday', 1: 'Weekend'})
    
    def hour_band(h):
        if 0 <= h < 6: return '1. Night (00-06)'
        elif 6 <= h < 12: return '2. Morning (06-12)'
        elif 12 <= h < 18: return '3. Afternoon (12-18)'
        else: return '4. Evening (18-24)'
    df_export['HourBand'] = df_export['HourOfCall'].apply(hour_band)
    
    df_export['ResponseTime_mins'] = (df_export['FirstPumpArriving_AttendanceTime'] / 60).round(2)
    
    def response_category(t):
        if pd.isna(t): return 'Unknown'
        elif t <= 240: return '1. Under 4 min (Target)'
        elif t <= 360: return '2. 4-6 min'
        elif t <= 480: return '3. 6-8 min'
        else: return '4. Over 8 min'
    df_export['ResponseCategory'] = df_export['FirstPumpArriving_AttendanceTime'].apply(response_category)
    
    df_export['MultiPumpLabel'] = df_export['MultiPump'].map({0: 'Single Pump', 1: 'Multiple Pumps'})
    df_export['FalseAlarmLabel'] = df_export['IsFalseAlarm'].map({0: 'Real Incident', 1: 'False Alarm'})
    
    return df_export
