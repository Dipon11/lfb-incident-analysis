
# business_questions.py
"""
Three reframed business questions with actionable insights.
Q1: Where to preposition pumps
Q2: Which properties to retrofit (ROI)
Q3: Temporal-spatial hotspots
"""

import pandas as pd
from config import *
from utils import log


class BusinessQuestions:
    """Actionable business insights."""
    
    def __init__(self, df, ml_results=None, output_dir='reports/'):
        self.df = df
        self.ml_results = ml_results or {}
        self.output_dir = output_dir
    
    def q1_preposition_analysis(self):
        """Q1: Where should we preposition pumps?"""
        log("\n" + "🚒 "*20)
        log("Q1: WHERE SHOULD WE PREPOSITION PUMPS?")
        log("🚒 "*20)
        
        variability = self.df.groupby(['IncGeo_WardName', 'HourOfCall'])[
            'ResponseTime_mins'
        ].agg(['mean', 'std', 'count']).reset_index()
        
        variability = variability[variability['count'] >= 5]
        variability = variability.sort_values('std', ascending=False).head(15)
        
        log("\nTop 15 Ward-Hour Combos (by response time std dev):")
        log(variability.round(2).to_string(index=False))
        
        log("\n✅ RECOMMENDATION:")
        log("   → Deploy mobile/flexible pump to high-variability wards")
        log("   → Focus on evenings (18:00-22:00) and weekends")
        log("   → Target: Reduce 95th percentile response time by 10-15%")
        
        return self
    
    def q2_retrofit_roi(self):
        """Q2: Which properties give best retrofit ROI?"""
        log("\n" + "💰 "*20)
        log("Q2: WHICH PROPERTIES GIVE BEST RETROFIT ROI?")
        log("💰 "*20)
        
        false_alarms = self.df[self.df['IsFalseAlarm'] == 1]
        
        roi_analysis = []
        for prop_type in self.df['PropertyCategory'].unique():
            subset = false_alarms[false_alarms['PropertyCategory'] == prop_type]
            if len(subset) == 0:
                continue
            
            count = len(subset)
            avg_pumps = subset['NumPumpsAttending'].mean()
            avg_time_hrs = subset['ResponseTime_mins'].mean() / 60
            annual_count = count / YEARS_OF_DATA
            annual_cost = annual_count * avg_pumps * avg_time_hrs * COST_PER_PUMP_HOUR
            
            retrofit_cost = (
                RETROFIT_COST_DWELLING if 'Dwelling' in prop_type
                else RETROFIT_COST_COMMERCIAL
            )
            payback_years = retrofit_cost / (annual_cost / 100) if annual_cost > 0 else 999
            
            roi_analysis.append({
                'PropertyType': prop_type,
                'FalseAlarmCount': count,
                'AnnualFalseAlarms': annual_count,
                'AnnualCost': annual_cost,
                'RetrofitCost': retrofit_cost,
                'PaybackYears': payback_years,
            })
        
        roi_df = pd.DataFrame(roi_analysis).sort_values('AnnualCost', ascending=False)
        
        log("\nROI Analysis by Property Type:")
        log(roi_df.to_string(index=False))
        
        total_annual = roi_df['AnnualCost'].sum()
        
        log(f"\n✅ RECOMMENDATIONS:")
        log(f"   Total annual false alarm cost: £{total_annual:,.0f}")
        log(f"   Phase 1: Retrofit {roi_df.iloc[0]['PropertyType']}")
        log(f"      Saves £{roi_df.iloc[0]['AnnualCost']:,.0f}/year")
        log(f"      Payback: {roi_df.iloc[0]['PaybackYears']:.1f} years")
        
        return self
    
    def q3_hotspot_clustering(self):
        """Q3: Temporal-spatial hotspots for surge deployment."""
        log("\n" + "🗺️ "*20)
        log("Q3: TEMPORAL-SPATIAL HOTSPOTS FOR SURGE DEPLOYMENT")
        log("🗺️ "*20)
        
        if 'Cluster' not in self.df.columns:
            log("⚠ Clusters not yet computed.")
            return self
        
        log(f"\nCluster Profiles:")
        for cid in range(Q3_OPTIMAL_K):
            cluster_df = self.df[self.df['Cluster'] == cid]
            count = len(cluster_df)
            
            log(f"\n   Cluster {cid} ({count:,} incidents)")
            log(f"      False Alarm Rate: {cluster_df['IsFalseAlarm'].mean()*100:.1f}%")
            log(f"      Multi-Pump Rate: {cluster_df['MultiPump'].mean()*100:.1f}%")
        
        log(f"\n✅ RECOMMENDATIONS:")
        log(f"   1. Deploy resources to highest-incident cluster")
        log(f"   2. Staff training in high false-alarm cluster")
        log(f"   3. Optimize station rotations by cluster patterns")
        
        return self
    
    def execute_all(self):
        """Run all three business questions."""
        self.q1_preposition_analysis()
        self.q2_retrofit_roi()
        self.q3_hotspot_clustering()
        return self
