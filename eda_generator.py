
# eda_generator.py
"""
All EDA visualizations. Reusable, modular.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils import create_figure, save_figure, setup_plot_style, log


class EDAGenerator:
    """Generate all EDA visualizations."""
    
    def __init__(self, df, output_dir='reports/'):
        self.df = df
        self.output_dir = output_dir
        setup_plot_style()
        log(f"EDA Generator initialized with {len(df):,} rows")
    
    def incident_distribution(self):
        """Incident type pie + bar chart."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        counts = self.df['IncidentGroup'].value_counts()
        pcts = self.df['IncidentGroup'].value_counts(normalize=True) * 100
        
        colors = ['#e74c3c', '#f39c12', '#3498db']
        axes[0].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                   colors=colors, startangle=90)
        axes[0].set_title('Incident Distribution (Pie)', fontweight='bold')
        
        axes[1].bar(range(len(counts)), counts.values, color=colors)
        axes[1].set_xticks(range(len(counts)))
        axes[1].set_xticklabels(counts.index, rotation=0)
        axes[1].set_ylabel('Count')
        axes[1].set_title('Incident Counts (Bar)', fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(counts.values):
            axes[1].text(i, v + 50, f'{v:,}', ha='center', fontweight='bold')
        
        save_figure(fig, '01_incident_distribution', self.output_dir)
        return self
    
    def temporal_patterns(self):
        """Hourly + day-of-week patterns."""
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        
        hourly = self.df['HourOfCall'].value_counts().sort_index()
        peak_hour = hourly.idxmax()
        axes[0].plot(hourly.index, hourly.values, marker='o', linewidth=2.5,
                    markersize=8, color='#e74c3c')
        axes[0].axvline(peak_hour, color='red', linestyle='--', alpha=0.7,
                       label=f'Peak: {peak_hour}:00')
        axes[0].fill_between(hourly.index, hourly.values, alpha=0.3, color='#e74c3c')
        axes[0].set_xlabel('Hour of Day')
        axes[0].set_ylabel('Incidents')
        axes[0].set_title('Incidents by Hour', fontweight='bold')
        axes[0].set_xticks(range(0, 24))
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday',
                    'Friday', 'Saturday', 'Sunday']
        day_counts = self.df['DayName'].value_counts().reindex(day_order)
        colors_day = ['#3498db'] * 5 + ['#e74c3c'] * 2
        axes[1].bar(range(7), day_counts.values, color=colors_day)
        axes[1].set_xticks(range(7))
        axes[1].set_xticklabels(day_order, rotation=45, ha='right')
        axes[1].set_ylabel('Incidents')
        axes[1].set_title('Incidents by Day of Week', fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        save_figure(fig, '02_temporal_patterns', self.output_dir)
        return self
    
    def response_time_distribution(self):
        """Response time histogram + boxplot."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        rt = self.df['ResponseTime_mins'].dropna()
        
        axes[0].hist(rt, bins=60, color='#4fc3f7', alpha=0.8, edgecolor='none')
        axes[0].axvline(rt.mean(), color='#ffd43b', linestyle='--', linewidth=2,
                       label=f'Mean: {rt.mean():.1f}m')
        axes[0].axvline(rt.median(), color='#69db7c', linestyle='--', linewidth=2,
                       label=f'Median: {rt.median():.1f}m')
        axes[0].set_xlabel('Response Time (minutes)')
        axes[0].set_ylabel('Count')
        axes[0].set_title('Response Time Distribution', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].boxplot(rt, vert=True, patch_artist=True,
                       boxprops=dict(facecolor='#4fc3f7', alpha=0.7),
                       medianprops=dict(color='#ffd43b', linewidth=2),
                       flierprops=dict(marker='o', color='#ff6b6b', markersize=4))
        axes[1].set_ylabel('Response Time (minutes)')
        axes[1].set_title('Response Time Box Plot', fontweight='bold')
        axes[1].set_xticklabels(['Response Time'])
        axes[1].grid(True, alpha=0.3)
        
        save_figure(fig, '03_response_time', self.output_dir)
        return self
    
    def resource_utilization(self):
        """Pump distribution: count and multi-pump ratio."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        pump_dist = self.df['NumPumpsAttending'].value_counts().sort_index()
        axes[0].bar(pump_dist.index, pump_dist.values, color='coral', edgecolor='black')
        axes[0].set_xlabel('Number of Pumps')
        axes[0].set_ylabel('Incidents')
        axes[0].set_title('Pump Distribution', fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(pump_dist.values):
            axes[0].text(pump_dist.index[i], v + 50, f'{v:,}', ha='center', fontweight='bold')
        
        multi = self.df['MultiPump'].value_counts()
        colors_multi = ['#3498db', '#e74c3c']
        axes[1].pie(multi.values, labels=['Single Pump', 'Multiple Pumps'],
                   autopct='%1.1f%%', colors=colors_multi, startangle=90)
        axes[1].set_title('Single vs Multi-Pump', fontweight='bold')
        
        save_figure(fig, '04_resource_utilization', self.output_dir)
        return self
    
    def response_by_property(self):
        """Average response time by property category."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        rt_by_prop = self.df.groupby('PropertyCategory')['ResponseTime_mins'].mean().sort_values()
        ax.barh(range(len(rt_by_prop)), rt_by_prop.values, color='steelblue')
        ax.set_yticks(range(len(rt_by_prop)))
        ax.set_yticklabels(rt_by_prop.index)
        ax.set_xlabel('Avg Response Time (minutes)')
        ax.set_title('Response Time by Property Category', fontweight='bold')
        ax.invert_yaxis()
        
        for i, v in enumerate(rt_by_prop.values):
            ax.text(v + 0.1, i, f'{v:.1f}m', va='center', fontweight='bold')
        
        save_figure(fig, '05_response_by_property', self.output_dir)
        return self
    
    def false_alarm_analysis(self):
        """False alarm breakdown by property."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        fa_prop = self.df[self.df['IsFalseAlarm']==1]['PropertyCategory'].value_counts()
        axes[0].barh(range(len(fa_prop)), fa_prop.values, color='#ff6b6b')
        axes[0].set_yticks(range(len(fa_prop)))
        axes[0].set_yticklabels(fa_prop.index)
        axes[0].set_xlabel('Count')
        axes[0].set_title('False Alarms by Property Type (Count)', fontweight='bold')
        axes[0].invert_yaxis()
        
        fa_rate = (self.df.groupby('PropertyCategory')['IsFalseAlarm'].mean() * 100).sort_values()
        axes[1].barh(range(len(fa_rate)), fa_rate.values, color='#f39c12')
        axes[1].set_yticks(range(len(fa_rate)))
        axes[1].set_yticklabels(fa_rate.index)
        axes[1].set_xlabel('False Alarm Rate (%)')
        axes[1].set_title('False Alarm Rate by Property Type (%)', fontweight='bold')
        axes[1].set_xlim(0, 100)
        axes[1].invert_yaxis()
        
        for i, v in enumerate(fa_rate.values):
            axes[1].text(v + 2, i, f'{v:.1f}%', va='center', fontweight='bold')
        
        save_figure(fig, '06_false_alarm_analysis', self.output_dir)
        return self
    
    def ward_distribution(self):
        """Top wards by incident count."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ward_counts = self.df['IncGeo_WardName'].value_counts().head(10)
        ax.barh(range(len(ward_counts)), ward_counts.values, color='#2ecc71')
        ax.set_yticks(range(len(ward_counts)))
        ax.set_yticklabels(ward_counts.index)
        ax.set_xlabel('Number of Incidents')
        ax.set_title('Top 10 Wards by Incident Count', fontweight='bold')
        ax.invert_yaxis()
        
        for i, v in enumerate(ward_counts.values):
            ax.text(v + 20, i, f'{v:,}', va='center', fontweight='bold')
        
        save_figure(fig, '07_ward_distribution', self.output_dir)
        return self
    
    def generate_all(self):
        """Run all EDA visualizations."""
        log("Generating EDA visualizations...")
        self.incident_distribution()
        self.temporal_patterns()
        self.response_time_distribution()
        self.resource_utilization()
        self.response_by_property()
        self.false_alarm_analysis()
        self.ward_distribution()
        log("✅ All EDA visualizations generated")
        return self
