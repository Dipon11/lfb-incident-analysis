
# data_processor.py
"""
Data loading, cleaning, feature engineering.
Single responsibility: raw data → clean dataframe
"""

import pandas as pd
import numpy as np
from config import *
from utils import log, outlier_bounds


class DataProcessor:
    """Modular data pipeline."""
    
    def __init__(self, filepath, borough_filter=BOROUGH):
        self.filepath = filepath
        self.borough_filter = borough_filter
        self.df = None
        self.rows_processed = {}
    
    def load(self):
        """Load and basic filtering."""
        self.df = pd.read_csv(self.filepath, encoding=ENCODING)
        rows_total = len(self.df)
        
        self.df = self.df[
            self.df['IncGeo_BoroughName'] == self.borough_filter
        ].reset_index(drop=True)
        
        self.rows_processed['after_load'] = len(self.df)
        log(f"Loaded {rows_total:,} total rows → {len(self.df):,} in {self.borough_filter}")
        return self
    
    def correct_dtypes(self):
        """Convert columns to correct types."""
        self.df['DateOfCall'] = pd.to_datetime(self.df['DateOfCall'])
        
        categorical_cols = [
            'IncidentGroup', 'StopCodeDescription', 'PropertyCategory',
            'PropertyType', 'AddressQualifier', 'IncGeo_BoroughName',
            'IncGeo_WardName', 'IncidentStationGround',
            'FirstPumpArriving_DeployedFromStation',
            'SpecialServiceType', 'SecondPumpArriving_DeployedFromStation'
        ]
        for col in categorical_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype('category')
        
        numeric_cols = [
            'HourOfCall', 'NumPumpsAttending',
            'NumStationsWithPumpsAttending', 'NumCalls',
            'PumpHoursRoundUp',
            'FirstPumpArriving_AttendanceTime',
            'SecondPumpArriving_AttendanceTime'
        ]
        for col in numeric_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        
        log("✅ Data types corrected")
        return self
    
    def handle_missing_values(self):
        """Fill structural NaNs, impute real ones."""
        col = 'FirstPumpArriving_AttendanceTime'
        if col in self.df.columns:
            missing_count = self.df[col].isnull().sum()
            if missing_count > 0:
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                log(f"✅ Imputed {missing_count} attendance times with median {median_val:.0f}s")
        
        log("✅ Missing values handled")
        return self
    
    def remove_outliers(self):
        """Remove extreme attendance times using IQR."""
        col = TARGET_COLUMN
        series = self.df[col].dropna()
        lower, upper, Q1, Q3, IQR = outlier_bounds(series, OUTLIER_IQR_MULTIPLIER)
        
        rows_before = len(self.df)
        self.df = self.df[
            (self.df[col] >= lower) & (self.df[col] <= upper)
        ].reset_index(drop=True)
        rows_removed = rows_before - len(self.df)
        
        self.rows_processed['after_outlier_removal'] = len(self.df)
        log(f"✅ Removed {rows_removed} outliers ({rows_removed/rows_before*100:.1f}%)")
        return self
    
    def drop_irrelevant_columns(self):
        """Drop ID, duplicates, leaky, and privacy-redacted columns."""
        cols_to_drop = [
            'IncidentNumber', 'UPRN', 'USRN',
            'ProperCase', 'FRS', 'IncGeo_BoroughCode', 'IncGeo_WardNameNew',
            'CalYear', 'PumpCount', 'IncGeo_BoroughName',
            'Postcode_full', 'Easting_m', 'Northing_m',
            'Easting_rounded', 'Northing_rounded',
            'PumpHoursRoundUp', 'Notional Cost (£)',
            'FirstPumpArriving_DeployedFromStation',
        ]
        cols_to_drop = [c for c in cols_to_drop if c in self.df.columns]
        self.df.drop(columns=cols_to_drop, inplace=True)
        
        log(f"✅ Dropped {len(cols_to_drop)} irrelevant columns")
        return self
    
    def remove_duplicates(self):
        """Remove exact row duplicates."""
        dupes = self.df.duplicated().sum()
        if dupes > 0:
            self.df = self.df.drop_duplicates().reset_index(drop=True)
            log(f"✅ Removed {dupes} duplicate rows")
        else:
            log(f"✅ No duplicates found")
        return self
    
    def engineer_features(self):
        """Create time-based and target features."""
        self.df['Year'] = self.df['DateOfCall'].dt.year
        self.df['Month'] = self.df['DateOfCall'].dt.month
        self.df['DayOfWeek'] = self.df['DateOfCall'].dt.dayofweek
        self.df['DayName'] = self.df['DateOfCall'].dt.day_name()
        self.df['Quarter'] = self.df['DateOfCall'].dt.quarter
        self.df['IsWeekend'] = self.df['DayOfWeek'].isin([5, 6]).astype(int)
        
        def hour_band(h):
            if 0 <= h < 6: return '1. Night (00-06)'
            elif 6 <= h < 12: return '2. Morning (06-12)'
            elif 12 <= h < 18: return '3. Afternoon (12-18)'
            else: return '4. Evening (18-24)'
        self.df['HourBand'] = self.df['HourOfCall'].apply(hour_band)
        
        self.df['MultiPump'] = (self.df['NumPumpsAttending'] > 1).astype(int)
        self.df['IsFalseAlarm'] = (self.df['IncidentGroup'] == 'False Alarm').astype(int)
        self.df['ResponseTime_mins'] = self.df['FirstPumpArriving_AttendanceTime'] / 60
        
        log("✅ Features engineered")
        return self
    
    def summary(self):
        """Print processing summary."""
        log(f"\n{'='*60}")
        log(f"DATA PROCESSING SUMMARY")
        log(f"{'='*60}")
        log(f"Final rows: {len(self.df):,}")
        log(f"Final columns: {len(self.df.columns)}")
        log(f"Date range: {self.df['DateOfCall'].min().date()} to {self.df['DateOfCall'].max().date()}")
        return self
    
    def get_clean_data(self):
        """Return clean dataframe."""
        return self.df
    
    def pipeline(self):
        """Run full cleaning pipeline."""
        return (self
                .load()
                .correct_dtypes()
                .handle_missing_values()
                .remove_outliers()
                .drop_irrelevant_columns()
                .remove_duplicates()
                .engineer_features()
                .summary()
                .get_clean_data())
