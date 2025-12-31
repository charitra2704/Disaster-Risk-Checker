import pandas as pd
import pymysql

# Read CSV
df = pd.read_csv('data/disasters.csv')
df.columns = df.columns.str.strip().str.lower()  # normalize columns

# Convert NaN to None for MySQL compatibility
df = df.where(pd.notnull(df), None)

# Connect to MySQL
conn = pymysql.connect(
    host='localhost',
    user='root',       # replace with your MySQL username
    password='DataBase2717', # replace with your MySQL password
    database='disaster_risk'
)
cursor = conn.cursor()

# Insert rows
for _, row in df.iterrows():
    # Create a tuple with None for NaN
    values = tuple(None if pd.isna(x) else x for x in row[
        ['segment_id', 'city_name', 'admin_ward', 'latitude', 'longitude',
         'catchment_id', 'elevation_m', 'dem_source', 'land_use', 'soil_group',
         'drainage_density_km_per_km2', 'storm_drain_proximity_m', 'storm_drain_type',
         'rainfall_source', 'historical_rainfall_intensity_mm_hr', 'return_period_years',
         'risk_labels']])
    
    cursor.execute("""
        INSERT INTO historical_segments (
            segment_id, city_name, admin_ward, latitude, longitude, catchment_id,
            elevation_m, dem_source, land_use, soil_group, drainage_density_km_per_km2,
            storm_drain_proximity_m, storm_drain_type, rainfall_source,
            historical_rainfall_intensity_mm_hr, return_period_years, risk_labels
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """, values)

conn.commit()
cursor.close()
conn.close()

print("CSV data imported successfully into MySQL!")
