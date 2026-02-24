import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

con = duckdb.connect()

# ══════════════════════════════════════════════════════════════════════════
# SETUP: Create view with year column
# ══════════════════════════════════════════════════════════════════════════
con.execute("""
    CREATE OR REPLACE VIEW medicare AS
    SELECT *,
        CAST(regexp_extract(filename, '(\d{4})\.csv', 1) AS INTEGER) AS year
    FROM read_csv_auto(
        '/Users/jayagrawal/Downloads/Medicare_Physician_Other_Practitioners_by_Provider_and_Service_*.csv',
        filename=true,
        ignore_errors=true
    )
""")

# ══════════════════════════════════════════════════════════════════════════
# Medicare Part B FFS Enrollment (Source: Neiman HPI)
# https://www.neimanhpi.org/medicare-beneficiary-enrollment-tool/
# ══════════════════════════════════════════════════════════════════════════
MEDICARE_ENROLLMENT = {
    2018: 33_366_109,
    2019: 33_077_390,
    2020: 32_245_820,
    2021: 30_842_701,
    2022: 29_655_517,
    2023: 28_575_462,
}

# ══════════════════════════════════════════════════════════════════════════
# STEP 1: Estimate Rural vs Urban FFS enrollment per year
#
# Methodology: Use the provider-level data to estimate the share of
# Medicare FFS beneficiaries in rural vs urban areas by year.
# We sum Tot_Benes (unique beneficiaries per provider-service line)
# grouped by state × rural/urban from ALL services (not just cardiac).
# This gives us a proxy for the geographic distribution of FFS
# beneficiaries. We then apply these proportions to the national
# Neiman HPI enrollment totals.
#
# Note: Tot_Benes overcounts because the same beneficiary can appear
# across multiple providers/services, but the RATIO of rural-to-urban
# beneficiaries remains a valid proxy for the enrollment split.
# ══════════════════════════════════════════════════════════════════════════
print("Computing rural/urban enrollment estimates...")
print("(This query scans all 18GB — may take a few minutes)\n")

enrollment_split_query = """
SELECT
    year,
    CASE
        WHEN Rndrng_Prvdr_RUCA <= 3.0 THEN 'Urban'
        WHEN Rndrng_Prvdr_RUCA > 3.0  THEN 'Rural'
        ELSE 'Unknown'
    END AS rural_urban,
    SUM(Tot_Benes) AS total_benes_proxy
FROM medicare
WHERE Rndrng_Prvdr_Cntry = 'US'
GROUP BY year, rural_urban
"""
enrollment_split = con.execute(enrollment_split_query).fetchdf()

# Remove Unknown, compute proportions
enrollment_split = enrollment_split[enrollment_split['rural_urban'] != 'Unknown'].copy()
yearly_totals = enrollment_split.groupby('year')['total_benes_proxy'].sum().reset_index()
yearly_totals.columns = ['year', 'yearly_total']
enrollment_split = enrollment_split.merge(yearly_totals, on='year')
enrollment_split['proportion'] = enrollment_split['total_benes_proxy'] / enrollment_split['yearly_total']
enrollment_split['national_enrollment'] = enrollment_split['year'].map(MEDICARE_ENROLLMENT)
enrollment_split['estimated_enrollment'] = (
    enrollment_split['proportion'] * enrollment_split['national_enrollment']
).round().astype(int)

print("Estimated Rural/Urban FFS Enrollment:")
print(enrollment_split[['year', 'rural_urban', 'proportion', 'estimated_enrollment']]
      .pivot(index='rural_urban', columns='year', values='estimated_enrollment')
      .applymap(lambda x: f'{x:,}'))
print()
print("Rural proportion by year:")
rural_props = enrollment_split[enrollment_split['rural_urban'] == 'Rural'][['year', 'proportion']]
for _, row in rural_props.iterrows():
    print(f"  {int(row['year'])}: {row['proportion']:.1%}")
print()

# Build lookup dict: (year, rural_urban) -> estimated_enrollment
enrollment_lookup = {}
for _, row in enrollment_split.iterrows():
    enrollment_lookup[(int(row['year']), row['rural_urban'])] = row['estimated_enrollment']

# Also do the same split for place of service (Facility vs Office)
pos_split_query = """
SELECT
    year,
    Place_Of_Srvc,
    SUM(Tot_Benes) AS total_benes_proxy
FROM medicare
WHERE Rndrng_Prvdr_Cntry = 'US'
  AND Place_Of_Srvc IN ('F', 'O')
GROUP BY year, Place_Of_Srvc
"""
pos_split = con.execute(pos_split_query).fetchdf()
pos_yearly = pos_split.groupby('year')['total_benes_proxy'].sum().reset_index()
pos_yearly.columns = ['year', 'yearly_total']
pos_split = pos_split.merge(pos_yearly, on='year')
pos_split['proportion'] = pos_split['total_benes_proxy'] / pos_split['yearly_total']
pos_split['national_enrollment'] = pos_split['year'].map(MEDICARE_ENROLLMENT)
pos_split['estimated_enrollment'] = (
    pos_split['proportion'] * pos_split['national_enrollment']
).round().astype(int)

pos_enrollment_lookup = {}
for _, row in pos_split.iterrows():
    pos_enrollment_lookup[(int(row['year']), row['Place_Of_Srvc'])] = row['estimated_enrollment']

# ══════════════════════════════════════════════════════════════════════════
# QUERY: Cardiac procedure detail data
# ══════════════════════════════════════════════════════════════════════════
QUERY_DETAIL = """
SELECT
    year,
    Rndrng_NPI,
    CASE
        WHEN HCPCS_Cd BETWEEN '75557' AND '75565' THEN 'Cardiac MRI'
        WHEN HCPCS_Cd = '75574'                    THEN 'Cardiac CTA'
        WHEN HCPCS_Cd IN ('78491','78492')          THEN 'Cardiac PET'
        WHEN HCPCS_Cd IN ('93306','93307','93308')  THEN 'Echo'
        WHEN HCPCS_Cd IN ('78451','78452')          THEN 'SPECT'
    END AS procedure_category,
    CASE
        WHEN Rndrng_Prvdr_RUCA <= 3.0 THEN 'Urban'
        WHEN Rndrng_Prvdr_RUCA > 3.0  THEN 'Rural'
        ELSE 'Unknown'
    END AS rural_urban,
    Place_Of_Srvc AS place_of_service,
    Rndrng_Prvdr_State_Abrvtn AS state,
    Tot_Srvcs
FROM medicare
WHERE HCPCS_Cd BETWEEN '75557' AND '75565'
   OR HCPCS_Cd = '75574'
   OR HCPCS_Cd IN ('78491','78492')
   OR HCPCS_Cd IN ('93306','93307','93308')
   OR HCPCS_Cd IN ('78451','78452')
"""

df_detail = con.execute(QUERY_DETAIL).fetchdf()
df_detail = df_detail[df_detail['procedure_category'].notna()].copy()

# ══════════════════════════════════════════════════════════════════════════
# Derived DataFrames
# ══════════════════════════════════════════════════════════════════════════
df_agg = (df_detail.groupby(['year', 'procedure_category', 'rural_urban', 'place_of_service'])
          .agg(total_services=('Tot_Srvcs', 'sum'),
               unique_npis=('Rndrng_NPI', 'nunique'))
          .reset_index())

df_per_npi = (df_detail.groupby(['year', 'procedure_category', 'Rndrng_NPI'])
              .agg(npi_total_services=('Tot_Srvcs', 'sum'))
              .reset_index())

df_agg['segment'] = df_agg['rural_urban'] + ' / ' + df_agg['place_of_service'].map({'F': 'Facility', 'O': 'Office'})
df_agg = df_agg[df_agg['rural_urban'] != 'Unknown']

PROC_ORDER = ['Echo', 'SPECT', 'Cardiac CTA', 'Cardiac MRI', 'Cardiac PET']
SEGMENTS = ['Urban / Facility', 'Urban / Office', 'Rural / Facility', 'Rural / Office']

# ══════════════════════════════════════════════════════════════════════════
# CHART 1: # of Procedures Over Time + by 4 segments
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 5, figsize=(24, 5), sharey=False)
fig.suptitle('Chart 1: Total Procedure Volume Over Time', fontsize=16, fontweight='bold')

trend = df_agg.groupby(['year', 'procedure_category'])['total_services'].sum().reset_index()
ax = axes[0]
for proc in PROC_ORDER:
    subset = trend[trend['procedure_category'] == proc]
    ax.plot(subset['year'], subset['total_services'], marker='o', label=proc, linewidth=2)
ax.set_title('All Combined', fontweight='bold')
ax.set_xlabel('Year'); ax.set_ylabel('Total Services')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

for i, seg in enumerate(SEGMENTS):
    ax = axes[i + 1]
    seg_data = df_agg[df_agg['segment'] == seg]
    seg_trend = seg_data.groupby(['year', 'procedure_category'])['total_services'].sum().reset_index()
    for proc in PROC_ORDER:
        subset = seg_trend[seg_trend['procedure_category'] == proc]
        if not subset.empty:
            ax.plot(subset['year'], subset['total_services'], marker='o', label=proc, linewidth=2)
    ax.set_title(seg, fontweight='bold'); ax.set_xlabel('Year')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()

# ══════════════════════════════════════════════════════════════════════════
# CHART 2: Unique NPIs Over Time + by 4 segments
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 5, figsize=(24, 5), sharey=False)
fig.suptitle('Chart 2: Unique Providers (NPIs) Over Time', fontsize=16, fontweight='bold')

npi_trend = df_agg.groupby(['year', 'procedure_category'])['unique_npis'].sum().reset_index()
ax = axes[0]
for proc in PROC_ORDER:
    subset = npi_trend[npi_trend['procedure_category'] == proc]
    ax.plot(subset['year'], subset['unique_npis'], marker='o', label=proc, linewidth=2)
ax.set_title('All Combined', fontweight='bold')
ax.set_xlabel('Year'); ax.set_ylabel('Unique NPIs')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

for i, seg in enumerate(SEGMENTS):
    ax = axes[i + 1]
    seg_data = df_agg[df_agg['segment'] == seg]
    seg_trend = seg_data.groupby(['year', 'procedure_category'])['unique_npis'].sum().reset_index()
    for proc in PROC_ORDER:
        subset = seg_trend[seg_trend['procedure_category'] == proc]
        if not subset.empty:
            ax.plot(subset['year'], subset['unique_npis'], marker='o', label=proc, linewidth=2)
    ax.set_title(seg, fontweight='bold'); ax.set_xlabel('Year')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()

# ══════════════════════════════════════════════════════════════════════════
# CHART 3: Mean Procedures per NPI Over Time
# ══════════════════════════════════════════════════════════════════════════
mean_per_npi = df_per_npi.groupby(['year', 'procedure_category'])['npi_total_services'].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 6))
for proc in PROC_ORDER:
    subset = mean_per_npi[mean_per_npi['procedure_category'] == proc]
    ax.plot(subset['year'], subset['npi_total_services'], marker='o', label=proc, linewidth=2)
ax.set_title('Chart 3: Mean Procedures per Unique NPI Over Time', fontsize=14, fontweight='bold')
ax.set_xlabel('Year'); ax.set_ylabel('Mean Services per NPI')
ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

# ══════════════════════════════════════════════════════════════════════════
# CHART 4: Median Procedures per NPI Over Time
# ══════════════════════════════════════════════════════════════════════════
median_per_npi = df_per_npi.groupby(['year', 'procedure_category'])['npi_total_services'].median().reset_index()
fig, ax = plt.subplots(figsize=(10, 6))
for proc in PROC_ORDER:
    subset = median_per_npi[median_per_npi['procedure_category'] == proc]
    ax.plot(subset['year'], subset['npi_total_services'], marker='o', label=proc, linewidth=2)
ax.set_title('Chart 4: Median Procedures per Unique NPI Over Time', fontsize=14, fontweight='bold')
ax.set_xlabel('Year'); ax.set_ylabel('Median Services per NPI')
ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

# ══════════════════════════════════════════════════════════════════════════
# CHART 5: Procedure Rate per 1,000 Medicare FFS Beneficiaries (Overall)
# ══════════════════════════════════════════════════════════════════════════
rate_df = trend.copy()
rate_df['enrollment'] = rate_df['year'].map(MEDICARE_ENROLLMENT)
rate_df['rate_per_1000'] = (rate_df['total_services'] / rate_df['enrollment']) * 1000

fig, ax = plt.subplots(figsize=(10, 6))
for proc in PROC_ORDER:
    subset = rate_df[rate_df['procedure_category'] == proc]
    ax.plot(subset['year'], subset['rate_per_1000'], marker='o', label=proc, linewidth=2)
ax.set_title('Chart 5: Procedure Rate per 1,000 Medicare FFS Beneficiaries\n(Source: Neiman HPI Enrollment Tool)',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Year'); ax.set_ylabel('Procedures per 1,000 Beneficiaries')
ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

# ══════════════════════════════════════════════════════════════════════════
# CHARTS 6, 7, 8: Heatmaps with SEGMENT-SPECIFIC denominators
# ══════════════════════════════════════════════════════════════════════════

# -- Build segment-specific rates --

# Rural/Urban rates: use estimated rural/urban enrollment as denominator
rate_by_ru = (df_agg.groupby(['year', 'procedure_category', 'rural_urban'])['total_services']
              .sum().reset_index())
rate_by_ru['enrollment'] = rate_by_ru.apply(
    lambda r: enrollment_lookup.get((int(r['year']), r['rural_urban']), np.nan), axis=1)
rate_by_ru['rate_per_1000'] = (rate_by_ru['total_services'] / rate_by_ru['enrollment']) * 1000

# Place of service rates: use estimated facility/office enrollment as denominator
rate_by_pos = (df_agg.groupby(['year', 'procedure_category', 'place_of_service'])['total_services']
               .sum().reset_index())
rate_by_pos['enrollment'] = rate_by_pos.apply(
    lambda r: pos_enrollment_lookup.get((int(r['year']), r['place_of_service']), np.nan), axis=1)
rate_by_pos['rate_per_1000'] = (rate_by_pos['total_services'] / rate_by_pos['enrollment']) * 1000

# ── CHART 6: Urban - Rural rate difference (segment-specific denominators) ──
urban_rate = rate_by_ru[rate_by_ru['rural_urban'] == 'Urban'][['year', 'procedure_category', 'rate_per_1000']]
rural_rate = rate_by_ru[rate_by_ru['rural_urban'] == 'Rural'][['year', 'procedure_category', 'rate_per_1000']]
diff_ur = urban_rate.merge(rural_rate, on=['year', 'procedure_category'], suffixes=('_urban', '_rural'))
diff_ur['rate_diff'] = diff_ur['rate_per_1000_urban'] - diff_ur['rate_per_1000_rural']
pivot_ur = diff_ur.pivot(index='procedure_category', columns='year', values='rate_diff').reindex(PROC_ORDER)

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(pivot_ur, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, linewidths=0.5)
ax.set_title('Chart 6: Procedure Rate Difference (Urban − Rural)\nper 1,000 Segment-Specific FFS Beneficiaries',
             fontsize=14, fontweight='bold')
ax.set_ylabel(''); ax.set_xlabel('Year'); plt.tight_layout(); plt.show()

# ── CHART 7: Facility - Office rate difference (segment-specific denominators) ──
fac_rate = rate_by_pos[rate_by_pos['place_of_service'] == 'F'][['year', 'procedure_category', 'rate_per_1000']]
off_rate = rate_by_pos[rate_by_pos['place_of_service'] == 'O'][['year', 'procedure_category', 'rate_per_1000']]
diff_fo = fac_rate.merge(off_rate, on=['year', 'procedure_category'], suffixes=('_facility', '_office'))
diff_fo['rate_diff'] = diff_fo['rate_per_1000_facility'] - diff_fo['rate_per_1000_office']
pivot_fo = diff_fo.pivot(index='procedure_category', columns='year', values='rate_diff').reindex(PROC_ORDER)

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(pivot_fo, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, linewidths=0.5)
ax.set_title('Chart 7: Procedure Rate Difference (Facility − Office)\nper 1,000 Segment-Specific FFS Beneficiaries',
             fontsize=14, fontweight='bold')
ax.set_ylabel(''); ax.set_xlabel('Year'); plt.tight_layout(); plt.show()

# ── CHART 8: Overall absolute rate heatmap ──────────────────────────────
rate_overall = rate_by_ru.groupby(['year', 'procedure_category']).agg(
    total_services=('total_services', 'sum')).reset_index()
rate_overall['enrollment'] = rate_overall['year'].map(MEDICARE_ENROLLMENT)
rate_overall['rate_per_1000'] = (rate_overall['total_services'] / rate_overall['enrollment']) * 1000
pivot_abs = rate_overall.pivot(index='procedure_category', columns='year', values='rate_per_1000').reindex(PROC_ORDER)

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(pivot_abs, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax, linewidths=0.5)
ax.set_title('Chart 8: Procedure Rate per 1,000 Medicare FFS Beneficiaries\n(Overall Heatmap)',
             fontsize=14, fontweight='bold')
ax.set_ylabel(''); ax.set_xlabel('Year'); plt.tight_layout(); plt.show()
