# BayRox BI Dashboard

## Description
BayRox Business Intelligence Dashboard is a comprehensive analytics and machine learning platform designed for BayRox Water Sports & Kiddie Rides. This dashboard provides real-time insights into financial operations, operational performance, customer analytics, and more, leveraging advanced machine learning models for demand forecasting, customer segmentation, equipment analytics, and pricing optimization.

## Features
- **Executive Summary**: Key performance indicators with balanced scorecard metrics
- **Financial Operations**: Revenue analysis, expense tracking, and profit margin calculations
- **Operational Performance**: Equipment utilization, peak hours analysis, and queue management
- **Customer Analytics**: Demographics, booking patterns, lifetime value, and satisfaction metrics
- **Accounting & Revenue**: Cash flow management, payment reconciliation, and accounts receivable
- **ML: Demand Forecasting**: Time series forecasting for daily bookings using Random Forest
- **ML: Customer Segmentation**: K-Means clustering for customer profiling and targeted marketing
- **ML: Equipment Analytics**: Predictive maintenance and utilization optimization
- **ML: Pricing Optimization**: Dynamic pricing strategies and revenue optimization

## Deployment to Streamlit Cloud
1. Fork or clone this repository to your GitHub account.
2. Sign up for a free account at [Streamlit Cloud](https://share.streamlit.io/).
3. Connect your GitHub repository to Streamlit Cloud.
4. Select the main branch and set the main file path to `BayRox_Dashboard.py`.
5. Click "Deploy" to launch your app on Streamlit Cloud.

## Usage
Once deployed, navigate through the sidebar to access different dashboard sections. Use the date filters to analyze specific time periods. Machine learning sections include interactive sliders and visualizations for model parameters and results.

## Data Source
The dashboard connects to a SQLite database (`bayrox_bi.db`) containing comprehensive business intelligence data including bookings, revenue, equipment usage, customer feedback, and more.

## Technologies Used
- **Streamlit**: Web app framework
- **Pandas & NumPy**: Data manipulation and analysis
- **Plotly**: Interactive visualizations
- **Scikit-learn**: Machine learning algorithms
- **SQLite**: Database management

## License
This project is proprietary to BayRox Water Sports & Kiddie Rides.