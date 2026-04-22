
# main.py
"""
Main orchestrator. Runs the full analysis pipeline.
"""

import os
import sys
import pandas as pd
from config import *
from data_processor import DataProcessor
from eda_generator import EDAGenerator
from models import MLModels
from business_questions import BusinessQuestions
from utils import log, create_export_dataframe


def main():
    """Run complete analysis pipeline."""
    
    log("="*70)
    log("LFB INCIDENT ANALYSIS — COMPLETE PIPELINE")
    log("="*70)
    
    # ─────────────── 1. LOAD & CLEAN DATA ───────────────
    log("\n📂 STEP 1: Loading and cleaning data...")
    processor = DataProcessor(DATA_PATH, BOROUGH)
    df = processor.pipeline()
    
    log(f"\n📊 Data Summary:")
    log(f"   Rows: {len(df):,}")
    log(f"   Columns: {len(df.columns)}")
    
    # ─────────────── 2. EXPLORATORY DATA ANALYSIS ───────────────
    log("\n📈 STEP 2: Running EDA...")
    eda = EDAGenerator(df, OUTPUT_DIR)
    eda.generate_all()
    
    # ─────────────── 3. MACHINE LEARNING MODELS ───────────────
    log("\n🤖 STEP 3: Training ML models...")
    ml = MLModels(df, OUTPUT_DIR)
    ml.q1_decision_tree().q1_logistic_regression()
    ml.q2_decision_tree().q2_logistic_regression()
    ml.q3_kmeans_clustering().summary()
    
    # Copy clusters to main df
    if 'Cluster' in df.columns:
        pass
    else:
        df['Cluster'] = ml.results.get('q3_kmeans', {}).get('clusters', 0)
    
    # ─────────────── 4. BUSINESS QUESTION ANALYSIS ───────────────
    log("\n🎯 STEP 4: Analyzing business questions...")
    bq = BusinessQuestions(df, ml.results, OUTPUT_DIR)
    bq.execute_all()
    
    # ─────────────── 5. EXPORT FOR POWER BI ───────────────
    log("\n📤 STEP 5: Exporting data for Power BI...")
    df_export = create_export_dataframe(df)
    
    export_cols = [
        'DateOfCall', 'Year', 'Month', 'MonthName', 'Quarter',
        'DayName', 'WeekType', 'HourOfCall', 'HourBand',
        'IncidentGroup', 'PropertyCategory', 'IncGeo_WardName',
        'IncidentStationGround', 'NumCalls', 'NumPumpsAttending',
        'MultiPump', 'MultiPumpLabel', 'IsFalseAlarm', 'FalseAlarmLabel',
        'FirstPumpArriving_AttendanceTime', 'ResponseTime_mins',
        'ResponseCategory'
    ]
    
    if 'Cluster' in df_export.columns:
        export_cols.append('Cluster')
    
    export_cols = [c for c in export_cols if c in df_export.columns]
    df_pb = df_export[export_cols]
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pb_path = f'{OUTPUT_DIR}LFB_HammersmithFulham_PowerBI.csv'
    df_pb.to_csv(pb_path, index=False, encoding='utf-8-sig')
    log(f"✅ Exported: {pb_path}")
    
    # ─────────────── 6. SUMMARY REPORT ───────────────
    log("\n" + "="*70)
    log("ANALYSIS COMPLETE ✅")
    log("="*70)
    
    log(f"\n📊 Key Findings:")
    log(f"   • Multi-pump incidents: {df['MultiPump'].sum():,} ({df['MultiPump'].mean()*100:.1f}%)")
    log(f"   • False alarms: {df['IsFalseAlarm'].sum():,} ({df['IsFalseAlarm'].mean()*100:.1f}%)")
    log(f"   • Avg response time: {df['ResponseTime_mins'].mean():.1f} minutes")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        log(f"ERROR: {str(e)}", level='ERROR')
        import traceback
        traceback.print_exc()
