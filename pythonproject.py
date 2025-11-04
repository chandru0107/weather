import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- 1. Data Generation ---

def generate_weather_data(days=365):
    """
    Generates a DataFrame with random weather data for a specified number of days.
    """
    print(f"Generating random weather data for {days} days...")
    
    # Create date range
    dates = pd.date_range(start='2024-01-01', periods=days, freq='D')
    
    # 1. Temperature (Seasonal Sine Wave + Noise)
    days_in_year = 365
    base_temp = 15  # Average yearly temp
    amplitude = 10  # Seasonal variation
    
    # Create a sine wave for seasonal temperature
    seasonal_variation = amplitude * -np.cos(2 * np.pi * np.arange(days) / days_in_year)
    daily_noise = np.random.normal(0, 2, days) # Daily random variation
    
    temp_c = base_temp + seasonal_variation + daily_noise
    
    # 2. Humidity (Inversely related to temp, with noise)
    base_humidity = 60
    humidity = base_humidity - (temp_c - base_temp) * 1.5 + np.random.normal(0, 10, days)
    humidity = np.clip(humidity, 20, 100) # Clip between 20% and 100%
    
    # 3. Wind Speed (Log-normal distribution)
    wind_speed_kph = np.random.lognormal(mean=1.5, sigma=0.5, size=days)
    wind_speed_kph = np.clip(wind_speed_kph, 0, 75)
    
    # 4. Precipitation (Zero-inflated exponential)
    # 70% chance of no rain
    rain_chance = np.random.rand(days)
    # If it rains, amount is from an exponential distribution
    rain_amount = np.random.exponential(scale=5.0, size=days)
    
    precipitation_mm = np.where(rain_chance < 0.7, 0, rain_amount)
    precipitation_mm = np.clip(precipitation_mm, 0, 50) # Clip max rain
    
    # 5. Weather Condition (Categorical)
    conditions = []
    for i in range(days):
        if precipitation_mm[i] > 5:
            conditions.append('Rainy')
        elif precipitation_mm[i] > 0.1:
            conditions.append('Drizzle')
        elif humidity[i] > 75 and temp_c[i] < 10:
            conditions.append('Foggy')
        elif humidity[i] > 65:
            conditions.append('Cloudy')
        elif temp_c[i] > 28:
            conditions.append('Hot & Sunny')
        else:
            conditions.append('Clear')
            
    # 6. Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Temperature_C': temp_c,
        'Humidity': humidity,
        'Wind_Speed_KPH': wind_speed_kph,
        'Precipitation_mm': precipitation_mm,
        'Weather_Condition': conditions
    })
    
    # 7. Add time features
    df['Month'] = df['Date'].dt.month_name()
    df['Day_of_Week'] = df['Date'].dt.day_name()
    
    print("Data generation complete.")
    return df

# --- 2. Visualization Creation ---

def create_weather_visuals(df):
    """
    Generates and saves 10 visualizations from the weather data.
    """
    print("Creating visualizations...")
    
    # Set theme
    sns.set_theme(style="whitegrid")
    
    # Define order for plots
    month_order = ['January', 'February', 'March', 'April', 'May', 'June', 
                   'July', 'August', 'September', 'October', 'November', 'December']
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

    # --- Visual 1: Line Plot - Temperature Over Time ---
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x='Date', y='Temperature_C', color='r')
    plt.title('Daily Average Temperature Over the Year', fontsize=16)
    plt.ylabel('Temperature (°C)')
    plt.xlabel('Date')
    plt.tight_layout()
    plt.savefig('1_temp_over_time.png')
    plt.close()

    # --- Visual 2: Line Plot - Humidity Over Time ---
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x='Date', y='Humidity', color='b')
    plt.title('Daily Average Humidity Over the Year', fontsize=16)
    plt.ylabel('Humidity (%)')
    plt.xlabel('Date')
    plt.tight_layout()
    plt.savefig('2_humidity_over_time.png')
    plt.close()

    # --- Visual 3: Histogram - Temperature Distribution ---
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Temperature_C'], kde=True, bins=30, color='darkorange')
    plt.title('Distribution of Daily Temperatures', fontsize=16)
    plt.xlabel('Temperature (°C)')
    plt.ylabel('Frequency (Days)')
    plt.savefig('3_temp_distribution.png')
    plt.close()

    # --- Visual 4: Histogram - Wind Speed Distribution ---
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Wind_Speed_KPH'], kde=True, bins=30, color='skyblue')
    plt.title('Distribution of Daily Wind Speeds', fontsize=16)
    plt.xlabel('Wind Speed (KPH)')
    plt.ylabel('Frequency (Days)')
    plt.savefig('4_wind_distribution.png')
    plt.close()

    # --- Visual 5: Scatter Plot - Temperature vs. Humidity ---
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='Temperature_C', y='Humidity', 
                    hue='Weather_Condition', alpha=0.7, s=50)
    plt.title('Temperature vs. Humidity', fontsize=16)
    plt.xlabel('Temperature (°C)')
    plt.ylabel('Humidity (%)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    plt.tight_layout()
    plt.savefig('5_temp_vs_humidity_scatter.png')
    plt.close()

    # --- Visual 6: Joint Plot - Temp vs. Humidity (Detailed) ---
    g = sns.JointGrid(data=df, x='Temperature_C', y='Humidity', height=8)
    g.plot_joint(sns.scatterplot, alpha=0.5)
    g.plot_marginals(sns.histplot, kde=True)
    g.fig.suptitle('Joint Distribution: Temperature and Humidity', y=1.02, fontsize=16)
    g.ax_joint.set_xlabel('Temperature (°C)')
    g.ax_joint.set_ylabel('Humidity (%)')
    plt.tight_layout()
    plt.savefig('6_jointplot_temp_humidity.png')
    plt.close()

    # --- Visual 7: Bar Plot - Total Precipitation by Month ---
    monthly_precip = df.groupby('Month')['Precipitation_mm'].sum().reindex(month_order)
    
    plt.figure(figsize=(12, 7))
    sns.barplot(x=monthly_precip.index, y=monthly_precip.values, palette="Blues_d")
    plt.title('Total Monthly Precipitation', fontsize=16)
    plt.xlabel('Month')
    plt.ylabel('Total Precipitation (mm)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('7_monthly_precipitation_bar.png')
    plt.close()

    # --- Visual 8: Box Plot - Temperature by Month ---
    plt.figure(figsize=(12, 7))
    sns.boxplot(data=df, x='Month', y='Temperature_C', order=month_order, palette="coolwarm")
    plt.title('Monthly Temperature Distribution', fontsize=16)
    plt.xlabel('Month')
    plt.ylabel('Temperature (°C)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('8_monthly_temp_boxplot.png')
    plt.close()

    # --- Visual 9: Correlation Heatmap ---
    plt.figure(figsize=(8, 6))
    numeric_cols = ['Temperature_C', 'Humidity', 'Wind_Speed_KPH', 'Precipitation_mm']
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='vlag', fmt='.2f', linewidths=0.5)
    plt.title('Correlation Matrix of Weather Metrics', fontsize=16)
    plt.tight_layout()
    plt.savefig('9_correlation_heatmap.png')
    plt.close()

    # --- Visual 10: Count Plot - Weather Conditions ---
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Weather_Condition', 
                  order=df['Weather_Condition'].value_counts().index,
                  palette="Set3")
    plt.title('Frequency of Weather Conditions', fontsize=16)
    plt.xlabel('Weather Condition')
    plt.ylabel('Count (Days)')
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig('10_weather_condition_count.png')
    plt.close()
    
    print("All visualizations saved as .png files.")

# --- Main execution ---
if _name_ == "_main_":
    weather_df = generate_weather_data(days=365)
    
    print("\n--- Sample Data Head ---")
    print(weather_df.head())
    
    create_weather_visuals(weather_df)
    
    print("\nScript execution finished.")