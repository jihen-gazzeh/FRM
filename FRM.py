import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import coint
from sklearn.impute import SimpleImputer
import seaborn as sns
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error

# Load the data
file_path = r'Fixing rate.xlsx'
df = pd.read_excel(file_path)

# Convert 'Date' column to datetime and set as index
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Handle missing values using median imputation
imputer = SimpleImputer(strategy='median')
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns, index=df.index)

# Extract currencies
currencies_imputed_df = df_imputed

# Step1: Pearson Correlation Analysis
correlation_matrix = currencies_imputed_df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', cbar=True)
plt.title('Correlation Matrix Heatmap of Currencies')
plt.show()

# Correlation of EUR with other currencies
correlation_with_eur = correlation_matrix['EUR']

# Top 5 currencies positively and negatively correlated with EUR
top_positive_corr = correlation_with_eur.nlargest(6).drop('EUR')  # Excluding EUR itself
top_negative_corr = correlation_with_eur.nsmallest(5)

# Step2: Cointegration Testing
eur_series = currencies_imputed_df['EUR']
cointegration_results = {}
for currency in currencies_imputed_df.columns:
    if currency != 'EUR':
        _, p_value, _ = coint(eur_series, currencies_imputed_df[currency])
        cointegration_results[currency] = p_value

# Sorting the cointegration results to find which currencies are cointegrated with EUR
sorted_cointegration = sorted(cointegration_results.items(), key=lambda x: x[1])

# Top 5 currencies with the lowest p-value (strongest evidence of cointegration)
top_cointegrated = dict(sorted_cointegration[:5])

# Plotting the correlation and cointegration results
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Correlation with EUR
axes[0].bar(top_positive_corr.index, top_positive_corr.values, color='green')
axes[0].set_title('Top Currencies Correlated with EUR')
axes[0].set_xlabel('Currency')
axes[0].set_ylabel('Correlation Coefficient')

# Plot 2: Cointegration with EUR (showing p-values)
axes[1].bar(top_cointegrated.keys(), top_cointegrated.values(), color='blue')
axes[1].set_title('Top Currencies Cointegrated with EUR (Lowest p-values)')
axes[1].set_xlabel('Currency')
axes[1].set_ylabel('P-value')

# Show the plots
plt.tight_layout()
plt.show()

# Step3: Time Series Decomposition for EUR
decomposition = seasonal_decompose(currencies_imputed_df['EUR'], model='multiplicative', period=30)

# Plot decomposition
plt.figure(figsize=(12, 8))

plt.subplot(411)
plt.plot(decomposition.observed, label='Observed', color='blue')
plt.title('EUR Time Series Decomposition: Observed')

plt.subplot(412)
plt.plot(decomposition.trend, label='Trend', color='orange')
plt.title('EUR Time Series Decomposition: Trend')

plt.subplot(413)
plt.plot(decomposition.seasonal, label='Seasonal', color='green')
plt.title('EUR Time Series Decomposition: Seasonal')

plt.subplot(414)
plt.plot(decomposition.resid, label='Residual', color='red')
plt.title('EUR Time Series Decomposition: Residual')

plt.tight_layout()
plt.show()

# Check for seasonality based on decomposition
seasonality_detected = decomposition.seasonal.std() > 0.01  # Threshold to detect seasonality

# Step4: ARIMA Model for Forecasting EUR for the Next Year using auto_arima
# Set seasonal=True only if seasonality is detected
auto_model = auto_arima(
    eur_series,
    seasonal=seasonality_detected,  # Set based on seasonality detection
    stepwise=True,   # Faster model selection
    trace=True,      # Print the selected parameters
    suppress_warnings=True
)

# Extract the best order (p, d, q)
best_order = auto_model.order
print(f"Best ARIMA Order: {best_order}")

# Fit the ARIMA model with the best order
model = ARIMA(eur_series, order=best_order)
model_fit = model.fit()

# Forecast for the next 100 business days
forecast_steps = 100
forecast_results = model_fit.get_forecast(steps=forecast_steps)
forecast = forecast_results.predicted_mean
conf_int = forecast_results.conf_int()  # 95% confidence interval

# Generate future dates for the forecast
forecast_dates = pd.date_range(start=eur_series.index[-1] + pd.Timedelta(days=1), periods=forecast_steps, freq='B')

# Create a DataFrame with forecast dates and forecast values
forecast_df = pd.DataFrame({
    'Forecast Date': forecast_dates,
    'Forecasted EUR': forecast,
    'Lower Bound': conf_int.iloc[:, 0],
    'Upper Bound': conf_int.iloc[:, 1]
})

# Save the forecast output to an Excel file
outputfile_path = r'Forecasted Fixing rate.xlsx'
forecast_df.to_excel(outputfile_path, index=False)

print(f"ARIMA forecast with dates saved successfully to {outputfile_path}")

# Calculate RMSE (Root Mean Squared Error) for the forecast
historical_data = eur_series[-forecast_steps:]
rmse = np.sqrt(mean_squared_error(historical_data, forecast))

# Print RMSE
print(f"RMSE for the forecast: {rmse}")

plt.figure(figsize=(12, 6))
plt.plot(eur_series.index, eur_series, label='Historical EUR', color='blue')
plt.plot(forecast_dates, forecast, label='Forecasted EUR', color='red')
plt.fill_between(forecast_dates, conf_int.iloc[:, 0], conf_int.iloc[:, 1], color='pink', alpha=0.5, label='95% Confidence Interval')
plt.title('EUR Forecast for the Next 12 Months')
plt.xlabel('Date')
plt.ylabel('EUR')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
