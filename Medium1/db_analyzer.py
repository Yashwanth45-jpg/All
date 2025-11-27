#!/usr/bin/env python3
"""
Database Insights Agent - AI CODEFIX 2025
Analyzes SQLite database and sends comprehensive report via email
"""

import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import smtplib
import argparse
import os
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import warnings
import numpy as np
import requests
import json
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True


class DatabaseAnalyzer:
    """Analyzes SQLite database and generates insights"""
    
    def __init__(self, db_path, gemini_api_key=None):
        self.db_path = db_path
        self.conn = None
        self.tables = []
        self.insights = []
        self.charts = []
        self.output_dir = "output"
        self.gemini_api_key = gemini_api_key
        self.ai_insights = []
        self.ai_summary = ""
        
        # Gemini API endpoint
        if self.gemini_api_key:
            self.gemini_endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key={self.gemini_api_key}"
            print("🤖 Gemini AI enabled for enhanced insights")
        else:
            self.gemini_endpoint = None
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
    def connect(self):
        """Connect to database"""
        try:
            self.conn = sqlite3.connect(self.db_path)
            print(f"✓ Connected to database: {self.db_path}")
            return True
        except Exception as e:
            print(f"✗ Error connecting to database: {e}")
            return False
    
    def discover_schema(self):
        """Discover all tables and their schema"""
        cursor = self.conn.cursor()
        
        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        self.tables = [row[0] for row in cursor.fetchall()]
        
        print(f"\n📊 Found {len(self.tables)} tables: {', '.join(self.tables)}")
        
        # Get schema for each table
        self.schema_info = {}
        for table in self.tables:
            cursor.execute(f"PRAGMA table_info({table});")
            columns = cursor.fetchall()
            self.schema_info[table] = columns
            print(f"\n  Table: {table}")
            for col in columns:
                print(f"    - {col[1]} ({col[2]})")
    
    def analyze_data(self):
        """Perform comprehensive data analysis"""
        print("\n🔍 Analyzing data...")
        
        self.table_stats = {}
        total_records = 0
        
        for table in self.tables:
            # Load data into pandas
            df = pd.read_sql_query(f"SELECT * FROM {table}", self.conn)
            
            stats = {
                'row_count': len(df),
                'columns': list(df.columns),
                'column_count': len(df.columns),
                'null_counts': df.isnull().sum().to_dict(),
                'data_types': df.dtypes.to_dict(),
                'numeric_stats': df.describe().to_dict() if len(df.select_dtypes(include='number').columns) > 0 else {},
                'dataframe': df
            }
            
            self.table_stats[table] = stats
            total_records += stats['row_count']
            
            print(f"  ✓ {table}: {stats['row_count']} records, {stats['column_count']} columns")
        
        self.total_records = total_records
        return self.generate_insights()
    
    def generate_insights(self):
        """Generate key insights from the data"""
        print("\n💡 Generating insights...")
        
        insights = []
        
        # Basic insights
        insights.append(f"Sales database contains {len(self.tables)} tables with {self.total_records:,} total records")
        
        # Sales-specific insights with advanced metrics
        if 'dbo_F_Sales_Transaction' in self.table_stats:
            df_sales = self.table_stats['dbo_F_Sales_Transaction']['dataframe']
            
            if 'Net Sales Amount' in df_sales.columns:
                total_sales = df_sales['Net Sales Amount'].sum()
                avg_sales = df_sales['Net Sales Amount'].mean()
                median_sales = df_sales['Net Sales Amount'].median()
                insights.append(f"Total sales revenue: ${total_sales:,.2f} with avg ${avg_sales:,.2f} (median: ${median_sales:,.2f})")
            
            if 'Gross Profit Amount' in df_sales.columns and 'Net Sales Amount' in df_sales.columns:
                total_profit = df_sales['Gross Profit Amount'].sum()
                total_sales = df_sales['Net Sales Amount'].sum()
                if total_sales > 0:
                    profit_margin = (total_profit / total_sales) * 100
                    insights.append(f"Total gross profit: ${total_profit:,.2f} (margin: {profit_margin:.2f}%)")
            
            # Top products analysis
            if 'Item Number' in df_sales.columns and 'Net Sales Amount' in df_sales.columns:
                top_products = df_sales.groupby('Item Number')['Net Sales Amount'].sum().nlargest(3)
                if len(top_products) > 0:
                    top_product = top_products.index[0]
                    top_revenue = top_products.iloc[0]
                    insights.append(f"Top product '{top_product}' generated ${top_revenue:,.2f} in revenue")
            
            # Sales velocity
            if 'Sales Quantity' in df_sales.columns and 'Posting Date' in df_sales.columns:
                total_qty = df_sales['Sales Quantity'].sum()
                df_sales['Posting Date'] = pd.to_datetime(df_sales['Posting Date'], errors='coerce')
                date_range = (df_sales['Posting Date'].max() - df_sales['Posting Date'].min()).days
                if date_range > 0:
                    daily_avg = total_qty / date_range
                    insights.append(f"Total units sold: {total_qty:,.0f} items (avg {daily_avg:.0f} units/day)")
                else:
                    insights.append(f"Total units sold: {total_qty:,.0f} items")
            
            # Discount analysis
            if 'Discount Amount' in df_sales.columns:
                total_discounts = df_sales['Discount Amount'].sum()
                discount_transactions = len(df_sales[df_sales['Discount Amount'] > 0])
                if total_discounts > 0:
                    insights.append(f"Total discounts given: ${total_discounts:,.2f} across {discount_transactions:,} transactions")
        
        # Customer insights with segmentation
        if '"dbo_D_Customer"' in self.table_stats:
            df_customer = self.table_stats['"dbo_D_Customer"']['dataframe']
            active_customers = len(df_customer[df_customer['Sales Activity Flag'] == 1]) if 'Sales Activity Flag' in df_customer.columns else len(df_customer)
            
            # Customer loyalty analysis
            if 'Loyalty Status' in df_customer.columns:
                loyal_customers = len(df_customer[df_customer['Loyalty Status'].str.contains('Active', na=False)])
                insights.append(f"Total customers: {len(df_customer):,} ({active_customers:,} active, {loyal_customers:,} loyal)")
            else:
                insights.append(f"Total customers: {len(df_customer):,} ({active_customers:,} active)")
            
            # Geography distribution
            if 'Customer Country' in df_customer.columns:
                countries = df_customer['Customer Country'].nunique()
                top_country = df_customer['Customer Country'].value_counts().index[0] if len(df_customer) > 0 else 'N/A'
                insights.append(f"Customers across {countries} countries (largest: {top_country})")
        
        # Sales Order insights with fulfillment metrics
        if 'dbo_F_Sales_Order' in self.table_stats:
            df_orders = self.table_stats['dbo_F_Sales_Order']['dataframe']
            total_orders = len(df_orders)
            
            if 'Order Status' in df_orders.columns:
                open_orders = len(df_orders[df_orders['Order Status'] == 'Open'])
                fulfillment_rate = ((total_orders - open_orders) / total_orders * 100) if total_orders > 0 else 0
                insights.append(f"Total orders: {total_orders:,} ({open_orders:,} open, {fulfillment_rate:.1f}% fulfilled)")
            
            if 'Net Order Amount' in df_orders.columns:
                avg_order_value = df_orders['Net Order Amount'].mean()
                insights.append(f"Average order value: ${avg_order_value:,.2f}")
        
        # AR insights with aging analysis
        if 'dbo_F_AR_Detail' in self.table_stats:
            df_ar = self.table_stats['dbo_F_AR_Detail']['dataframe']
            if 'Txn Amount' in df_ar.columns:
                total_ar = df_ar['Txn Amount'].sum()
                
                # Aging analysis
                if 'Age Band' in df_ar.columns:
                    current_ar = df_ar[df_ar['Age Band'] == 'Current']['Txn Amount'].sum() if 'Current' in df_ar['Age Band'].values else 0
                    current_pct = (current_ar / total_ar * 100) if total_ar > 0 else 0
                    insights.append(f"Accounts receivable: ${total_ar:,.2f} ({current_pct:.1f}% current)")
                else:
                    insights.append(f"Total accounts receivable: ${total_ar:,.2f}")
        
        # Item insights with category breakdown
        if '"dbo_D_Item"' in self.table_stats:
            df_items = self.table_stats['"dbo_D_Item"']['dataframe']
            total_items = len(df_items)
            
            if 'Item Category Desc' in df_items.columns:
                categories = df_items['Item Category Desc'].nunique()
                insights.append(f"Product catalog: {total_items:,} items across {categories} categories")
            else:
                insights.append(f"Product catalog: {total_items:,} items available")
        
        self.insights = insights[:15]  # Keep top 15 insights
        
        for i, insight in enumerate(self.insights, 1):
            print(f"  {i}. {insight}")
        
        return self.insights
    
    def generate_ai_insights(self):
        """Generate AI-powered insights using Gemini"""
        if not self.gemini_endpoint:
            return
        
        print("\n🤖 Generating AI-powered insights with Gemini...")
        
        try:
            # Prepare database summary for AI
            db_context = {
                "tables": len(self.tables),
                "total_records": self.total_records,
                "insights": self.insights[:10],
                "table_info": []
            }
            
            # Add key table information
            for table_name, stats in list(self.table_stats.items())[:5]:
                db_context["table_info"].append({
                    "name": table_name,
                    "records": stats.get('row_count', 0),
                    "columns": stats.get('column_count', 0)
                })
            
            # Generate database summary
            summary_prompt = f"""Analyze this sales database and provide a concise executive summary (3-4 sentences):

Database Overview:
- Tables: {db_context['tables']}
- Total Records: {db_context['total_records']:,}

Key Metrics:
{chr(10).join(['- ' + insight for insight in self.insights[:8]])}

Provide a high-level business summary focusing on overall performance, key strengths, and potential areas of concern."""

            summary_response = self._call_gemini_api(summary_prompt)
            if summary_response:
                self.ai_summary = summary_response.strip()
                print(f"  ✓ AI Summary generated")
            
            # Generate strategic insights
            insights_prompt = f"""Based on this sales database analysis, provide 5 strategic business insights:

Key Findings:
{chr(10).join(['- ' + insight for insight in self.insights[:10]])}

Provide 5 actionable insights that would be valuable for business decision-making. Focus on:
1. Revenue optimization opportunities
2. Customer retention strategies
3. Product performance analysis
4. Operational efficiency improvements
5. Risk mitigation areas

Format each insight as a single clear sentence."""

            insights_response = self._call_gemini_api(insights_prompt)
            if insights_response:
                # Parse AI insights
                self.ai_insights = [
                    line.strip().lstrip('0123456789.-) ') 
                    for line in insights_response.split('\n') 
                    if line.strip() and not line.strip().startswith('#')
                ][:5]
                
                print(f"  ✓ {len(self.ai_insights)} AI insights generated")
                for i, insight in enumerate(self.ai_insights, 1):
                    print(f"    {i}. {insight[:80]}...")
            
        except Exception as e:
            print(f"  ⚠️ AI insight generation failed: {e}")
            self.ai_summary = ""
            self.ai_insights = []
    
    def _call_gemini_api(self, prompt):
        """Call Gemini API with REST"""
        try:
            headers = {'Content-Type': 'application/json'}
            data = {
                "contents": [{
                    "parts": [{
                        "text": prompt
                    }]
                }]
            }
            
            response = requests.post(self.gemini_endpoint, headers=headers, json=data, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                if 'candidates' in result and len(result['candidates']) > 0:
                    return result['candidates'][0]['content']['parts'][0]['text']
            else:
                print(f"    API Error: {response.status_code} - {response.text[:100]}")
                return None
                
        except Exception as e:
            print(f"    API call failed: {e}")
            return None
    
    def create_visualizations(self):
        """Generate professional visualizations"""
        print("\n📈 Creating visualizations...")
        
        chart_paths = []
        
        # Chart 1: Sales Revenue Trend Over Time (if sales transaction data exists)
        if 'dbo_F_Sales_Transaction' in self.table_stats:
            df_sales = self.table_stats['dbo_F_Sales_Transaction']['dataframe']
            if 'Posting Date' in df_sales.columns and 'Net Sales Amount' in df_sales.columns:
                plt.figure(figsize=(12, 6))
                df_sales['Posting Date'] = pd.to_datetime(df_sales['Posting Date'], errors='coerce')
                df_sales_grouped = df_sales.groupby(df_sales['Posting Date'].dt.to_period('M'))['Net Sales Amount'].sum()
                df_sales_grouped.index = df_sales_grouped.index.to_timestamp()
                
                plt.plot(df_sales_grouped.index, df_sales_grouped.values, marker='o', linewidth=2, markersize=5, color='#2E86AB')
                plt.fill_between(df_sales_grouped.index, df_sales_grouped.values, alpha=0.3, color='#A1C4D0')
                plt.title('Sales Revenue Trend Over Time', fontsize=16, fontweight='bold', pad=20)
                plt.xlabel('Date', fontsize=12)
                plt.ylabel('Net Sales Amount ($)', fontsize=12)
                plt.xticks(rotation=45)
                plt.grid(True, alpha=0.3, linestyle='--')
                plt.tight_layout()
                chart_path = f"{self.output_dir}/chart1_sales_trend.png"
                plt.savefig(chart_path, dpi=300, bbox_inches='tight')
                plt.close()
                chart_paths.append(chart_path)
                print(f"  ✓ Chart 1: Sales trend chart saved")
        
        # Chart 2: Top Products by Revenue/Quantity
        if 'dbo_F_Sales_Transaction' in self.table_stats:
            df_sales = self.table_stats['dbo_F_Sales_Transaction']['dataframe']
            if 'Item Number' in df_sales.columns and 'Net Sales Amount' in df_sales.columns:
                plt.figure(figsize=(12, 6))
                top_products = df_sales.groupby('Item Number')['Net Sales Amount'].sum().nlargest(15)
                top_products.plot(kind='barh', color='#06A77D', edgecolor='black')
                plt.title('Top 15 Products by Sales Revenue', fontsize=16, fontweight='bold', pad=20)
                plt.xlabel('Net Sales Amount ($)', fontsize=12)
                plt.ylabel('Product', fontsize=12)
                plt.tight_layout()
                chart_path = f"{self.output_dir}/chart2_top_products.png"
                plt.savefig(chart_path, dpi=300, bbox_inches='tight')
                plt.close()
                chart_paths.append(chart_path)
                print(f"  ✓ Chart 2: Top products chart saved")
        
        # Chart 3: Customer Geography Distribution
        if '"dbo_D_Customer"' in self.table_stats:
            df_customer = self.table_stats['"dbo_D_Customer"']['dataframe']
            if 'Customer State/Prov' in df_customer.columns:
                plt.figure(figsize=(10, 8))
                state_counts = df_customer['Customer State/Prov'].value_counts().head(10)
                colors = plt.cm.Set3(range(len(state_counts)))
                wedges, texts, autotexts = plt.pie(state_counts, labels=state_counts.index, autopct='%1.1f%%', 
                       startangle=90, colors=colors, textprops={'fontsize': 10})
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')
                plt.title('Customer Distribution by State/Province', fontsize=16, fontweight='bold', pad=20)
                plt.axis('equal')
                plt.tight_layout()
                chart_path = f"{self.output_dir}/chart3_customer_geography.png"
                plt.savefig(chart_path, dpi=300, bbox_inches='tight')
                plt.close()
                chart_paths.append(chart_path)
                print(f"  ✓ Chart 3: Customer geography chart saved")
        

        # Chart 4: Profit Margin Analysis
        if len(chart_paths) < 3 and 'dbo_F_Sales_Transaction' in self.table_stats:
            df_sales = self.table_stats['dbo_F_Sales_Transaction']['dataframe']
            if 'Gross Profit Amount' in df_sales.columns and 'Net Sales Amount' in df_sales.columns:
                df_sales['Profit Margin %'] = (df_sales['Gross Profit Amount'] / df_sales['Net Sales Amount'].replace(0, 1)) * 100
                plt.figure(figsize=(12, 6))
                plt.hist(df_sales['Profit Margin %'].dropna(), bins=50, color='#F18F01', edgecolor='black', alpha=0.7)
                plt.axvline(df_sales['Profit Margin %'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df_sales["Profit Margin %"].mean():.1f}%')
                plt.title('Profit Margin Distribution', fontsize=16, fontweight='bold', pad=20)
                plt.xlabel('Profit Margin (%)', fontsize=12)
                plt.ylabel('Frequency', fontsize=12)
                plt.legend()
                plt.grid(True, alpha=0.3, axis='y')
                plt.tight_layout()
                chart_path = f"{self.output_dir}/chart4_profit_margin.png"
                plt.savefig(chart_path, dpi=300, bbox_inches='tight')
                plt.close()
                chart_paths.append(chart_path)
                print(f"  ✓ Chart 4: Profit margin distribution saved")
        
        # Chart 5: Sales by Category (if Item data available)
        if len(chart_paths) < 3 and '"dbo_D_Item"' in self.table_stats:
            df_items = self.table_stats['"dbo_D_Item"']['dataframe']
            if 'Item Category Desc' in df_items.columns:
                plt.figure(figsize=(10, 6))
                category_counts = df_items['Item Category Desc'].value_counts().head(10)
                category_counts.plot(kind='bar', color='#C73E1D', edgecolor='black')
                plt.title('Product Distribution by Category', fontsize=16, fontweight='bold', pad=20)
                plt.xlabel('Category', fontsize=12)
                plt.ylabel('Number of Products', fontsize=12)
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                chart_path = f"{self.output_dir}/chart5_categories.png"
                plt.savefig(chart_path, dpi=300, bbox_inches='tight')
                plt.close()
                chart_paths.append(chart_path)
                print(f"  ✓ Chart 5: Product categories chart saved")
        
        # Chart 6: Database Overview - Table Sizes (always generate)
        if len(self.table_stats) > 0:
            plt.figure(figsize=(14, 8))
            table_data = []
            for table, stats in self.table_stats.items():
                display_name = table.replace('dbo_', '').replace('"', '').replace('dbo_F_', 'F_').replace('dbo_D_', 'D_')[:30]
                table_data.append({
                    'table': display_name,
                    'records': stats['row_count']
                })
            
            table_df = pd.DataFrame(table_data).sort_values('records', ascending=True)
            
            # Remove duplicates and keep unique tables
            table_df = table_df.drop_duplicates(subset=['table'])
            
            colors_gradient = plt.cm.viridis(np.linspace(0.2, 0.9, len(table_df)))
            bars = plt.barh(table_df['table'], table_df['records'], color=colors_gradient, edgecolor='black', linewidth=0.5)
            
            plt.title('Database Table Sizes (Record Count)', fontsize=16, fontweight='bold', pad=20)
            plt.xlabel('Number of Records', fontsize=12)
            plt.ylabel('Table Name', fontsize=12)
            if table_df['records'].max() > 10000:
                plt.xscale('log')
            
            # Add value labels on bars
            for i, (idx, row) in enumerate(table_df.iterrows()):
                plt.text(row['records'], i, f" {row['records']:,}", va='center', fontsize=9)
            
            plt.grid(axis='x', alpha=0.3, linestyle='--')
            plt.tight_layout()
            chart_path = f"{self.output_dir}/chart6_table_sizes.png"
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            chart_paths.append(chart_path)
            print(f"  ✓ Chart 6: Table sizes chart saved")
        
        # Chart 7: Sales Performance Dashboard (if sales data exists)
        if 'dbo_F_Sales_Transaction' in self.table_stats:
            df_sales = self.table_stats['dbo_F_Sales_Transaction']['dataframe']
            
            if 'Posting Date' in df_sales.columns and 'Net Sales Amount' in df_sales.columns:
                df_sales['Posting Date'] = pd.to_datetime(df_sales['Posting Date'], errors='coerce')
                df_sales['YearMonth'] = df_sales['Posting Date'].dt.to_period('M')
                
                monthly_data = df_sales.groupby('YearMonth').agg({
                    'Net Sales Amount': 'sum',
                    'Sales Quantity': 'sum' if 'Sales Quantity' in df_sales.columns else 'count',
                    'Gross Profit Amount': 'sum' if 'Gross Profit Amount' in df_sales.columns else 'count'
                }).reset_index()
                
                monthly_data['YearMonth'] = monthly_data['YearMonth'].dt.to_timestamp()
                
                fig, axes = plt.subplots(2, 2, figsize=(16, 10))
                fig.suptitle('Sales Performance Dashboard', fontsize=18, fontweight='bold', y=1.00)
                
                # Monthly revenue
                axes[0, 0].plot(monthly_data['YearMonth'], monthly_data['Net Sales Amount']/1000, 
                               marker='o', linewidth=2, color='#2E86AB', markersize=6)
                axes[0, 0].fill_between(monthly_data['YearMonth'], monthly_data['Net Sales Amount']/1000, 
                                       alpha=0.3, color='#A1C4D0')
                axes[0, 0].set_title('Monthly Revenue Trend', fontweight='bold')
                axes[0, 0].set_ylabel('Revenue ($1000s)')
                axes[0, 0].grid(True, alpha=0.3)
                axes[0, 0].tick_params(axis='x', rotation=45)
                
                # Quarterly comparison
                if 'Gross Profit Amount' in df_sales.columns:
                    axes[0, 1].bar(range(len(monthly_data)), monthly_data['Gross Profit Amount']/1000, 
                                  color='#06A77D', alpha=0.7, edgecolor='black')
                    axes[0, 1].set_title('Monthly Gross Profit', fontweight='bold')
                    axes[0, 1].set_ylabel('Profit ($1000s)')
                    axes[0, 1].grid(axis='y', alpha=0.3)
                    axes[0, 1].set_xticks([])
                
                # Sales quantity trend
                if 'Sales Quantity' in df_sales.columns:
                    axes[1, 0].plot(monthly_data['YearMonth'], monthly_data['Sales Quantity'], 
                                   marker='s', linewidth=2, color='#F18F01', markersize=6)
                    axes[1, 0].set_title('Monthly Units Sold', fontweight='bold')
                    axes[1, 0].set_ylabel('Quantity')
                    axes[1, 0].grid(True, alpha=0.3)
                    axes[1, 0].tick_params(axis='x', rotation=45)
                
                # Revenue vs Profit margin
                if 'Gross Profit Amount' in df_sales.columns:
                    monthly_data['Margin%'] = (monthly_data['Gross Profit Amount'] / 
                                              monthly_data['Net Sales Amount'] * 100)
                    axes[1, 1].plot(monthly_data['YearMonth'], monthly_data['Margin%'], 
                                   marker='D', linewidth=2, color='#C73E1D', markersize=6)
                    axes[1, 1].axhline(monthly_data['Margin%'].mean(), color='red', 
                                      linestyle='--', linewidth=1.5, label=f'Avg: {monthly_data["Margin%"].mean():.1f}%')
                    axes[1, 1].set_title('Profit Margin Trend', fontweight='bold')
                    axes[1, 1].set_ylabel('Margin %')
                    axes[1, 1].legend()
                    axes[1, 1].grid(True, alpha=0.3)
                    axes[1, 1].tick_params(axis='x', rotation=45)
                
                plt.tight_layout()
                chart_path = f"{self.output_dir}/chart7_sales_dashboard.png"
                plt.savefig(chart_path, dpi=300, bbox_inches='tight')
                plt.close()
                chart_paths.append(chart_path)
                print(f"  ✓ Chart 7: Sales performance dashboard saved")
        
        self.charts = chart_paths
        return chart_paths
    
    def generate_pdf_report(self):
        """Generate concise summary PDF report"""
        print("\n📄 Generating PDF report...")
        
        pdf_path = f"{self.output_dir}/database_analysis_report.pdf"
        doc = SimpleDocTemplate(pdf_path, pagesize=letter,
                               rightMargin=72, leftMargin=72,
                               topMargin=72, bottomMargin=18)
        
        # Container for the 'Flowable' objects
        elements = []
        
        # Define styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f4788'),
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2e5090'),
            spaceAfter=12,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        )
        
        # Title
        elements.append(Paragraph("Database Analysis Summary Report", title_style))
        elements.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", styles['Normal']))
        elements.append(Spacer(1, 20))
        
        # Executive Summary
        elements.append(Paragraph("EXECUTIVE SUMMARY", heading_style))
        
        overview_data = [
            ['Metric', 'Value'],
            ['Database File', os.path.basename(self.db_path)],
            ['Total Tables', str(len(self.tables))],
            ['Total Records', f"{self.total_records:,}"],
            ['Analysis Date', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        ]
        
        overview_table = Table(overview_data, colWidths=[2.5*inch, 3.5*inch])
        overview_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f4788')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(overview_table)
        elements.append(Spacer(1, 20))
        
        # AI-Generated Summary (if available)
        if self.ai_summary:
            elements.append(Paragraph("AI-POWERED EXECUTIVE SUMMARY", heading_style))
            elements.append(Paragraph(self.ai_summary, styles['Normal']))
            elements.append(Spacer(1, 20))
        
        # Key Insights
        elements.append(Paragraph("KEY BUSINESS INSIGHTS", heading_style))
        for i, insight in enumerate(self.insights[:10], 1):
            elements.append(Paragraph(f"<b>{i}.</b> {insight}", styles['Normal']))
            elements.append(Spacer(1, 8))
        elements.append(Spacer(1, 15))
        
        # AI Strategic Insights (if available)
        if self.ai_insights:
            elements.append(Paragraph("AI STRATEGIC RECOMMENDATIONS", heading_style))
            for i, insight in enumerate(self.ai_insights, 1):
                elements.append(Paragraph(f"<b>{i}.</b> {insight}", styles['Normal']))
                elements.append(Spacer(1, 8))
            elements.append(Spacer(1, 15))
        
        # Tables Summary
        elements.append(Paragraph("DATABASE TABLES SUMMARY", heading_style))
        elements.append(Paragraph(f"<b>Total Tables: {len(self.tables)}</b>", styles['Normal']))
        elements.append(Spacer(1, 8))
        
        # Create table data for top 10 largest tables
        table_summary = []
        for table in sorted(self.tables, key=lambda t: self.table_stats.get(t, {}).get('row_count', 0), reverse=True)[:10]:
            stats = self.table_stats.get(table, {})
            display_name = table.replace('dbo_', '').replace('"', '')[:40]
            table_summary.append(f"• {display_name}: {stats.get('row_count', 0):,} records")
        
        for item in table_summary:
            elements.append(Paragraph(item, styles['Normal']))
        
        elements.append(Spacer(1, 20))
        
        # Visualizations Summary
        elements.append(PageBreak())
        elements.append(Paragraph("DATA VISUALIZATIONS", heading_style))
        elements.append(Paragraph("The following charts provide visual insights into the data:", styles['Normal']))
        elements.append(Spacer(1, 12))
        
        for i, chart_path in enumerate(self.charts[:4], 1):  # Show first 4 charts
            if os.path.exists(chart_path):
                chart_name = os.path.basename(chart_path).replace('_', ' ').replace('.png', '').title()
                elements.append(Paragraph(f"<b>{chart_name}</b>", styles['Heading3']))
                img = Image(chart_path, width=5.5*inch, height=3.2*inch)
                elements.append(img)
                elements.append(Spacer(1, 15))
        
        # Footer
        elements.append(PageBreak())
        elements.append(Spacer(1, 100))
        elements.append(Paragraph("CONCLUSION", heading_style))
        elements.append(Paragraph(
            f"This automated analysis processed {self.total_records:,} records across {len(self.tables)} tables, "
            f"providing comprehensive insights into the database structure and contents. "
            f"For detailed analysis and additional visualizations, please refer to the attached charts.",
            styles['Normal']
        ))
        elements.append(Spacer(1, 20))
        elements.append(Paragraph(
            f"<i>Report generated by Database Insights Agent on {datetime.now().strftime('%B %d, %Y')}</i>",
            styles['Normal']
        ))
        
        # Build PDF
        doc.build(elements)
        print(f"  ✓ PDF report saved: {pdf_path}")
        
        return pdf_path
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            print("\n✓ Database connection closed")


class EmailSender:
    """Handles email sending with attachments"""
    
    def __init__(self, smtp_server="smtp.gmail.com", smtp_port=587):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
    
    def send_report(self, sender_email, sender_password, recipient_email, 
                   subject, body, pdf_path, chart_paths, team_name="TensorAI Team", analyzer=None):
        """Send email with PDF report and chart attachments in business format"""
        print("\n📧 Preparing professional business email...")
        
        # Get AI insights from analyzer if provided
        ai_summary = analyzer.ai_summary if analyzer else ""
        ai_insights = analyzer.ai_insights if analyzer else []
        
        # Extract data from body text
        summary_section = ""
        insights_list = []
        
        try:
            parts = body.split('=== DATABASE SUMMARY ===')
            if len(parts) > 1:
                summary_part = parts[1].split('=== KEY INSIGHTS ===')[0].strip()
                summary_lines = [line.strip() for line in summary_part.split('\n') if line.strip() and line.strip().startswith('-')]
                for line in summary_lines:
                    line = line.replace('- ', '')
                    if ': ' in line:
                        label, value = line.split(': ', 1)
                        summary_section += f'<div class="metric"><span class="metric-label">{label}</span><span class="metric-value">{value}</span></div>\n'
            
            parts = body.split('=== KEY INSIGHTS ===')
            if len(parts) > 1:
                insights_part = parts[1].split('=== ATTACHMENTS ===')[0].strip()
                insights_list = [line.strip() for line in insights_part.split('\n') if line.strip() and not line.strip().startswith('===')]
        except:
            summary_section = '<p>Database analysis completed successfully.</p>'
            insights_list = ['Comprehensive analysis performed', 'Data insights generated', 'Visualizations created']
        
        # Create message
        msg = MIMEMultipart('alternative')
        msg['From'] = f"{team_name} <{sender_email}>"
        msg['To'] = recipient_email
        msg['Subject'] = subject
        
        # Create HTML email body with professional formatting
        insights_html = ''.join([f'<li>{insight}</li>' for insight in insights_list[:5]])
        
        html_body = f"""<!DOCTYPE html>
<html>
<head>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333333;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
        }}
        .header {{
            background: linear-gradient(135deg, #1f4788 0%, #2e5090 100%);
            color: white;
            padding: 30px;
            border-radius: 10px 10px 0 0;
            text-align: center;
        }}
        .header h1 {{
            margin: 0;
            font-size: 28px;
        }}
        .content {{
            background: #f9f9f9;
            padding: 30px;
            border-left: 4px solid #1f4788;
            border-right: 4px solid #1f4788;
        }}
        .section {{
            background: white;
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .section h2 {{
            color: #1f4788;
            border-bottom: 2px solid #2e5090;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .metric {{
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #eeeeee;
        }}
        .metric:last-child {{
            border-bottom: none;
        }}
        .metric-label {{
            font-weight: 600;
            color: #555;
        }}
        .metric-value {{
            color: #1f4788;
            font-weight: bold;
        }}
        .insights {{
            list-style: none;
            padding-left: 0;
        }}
        .insights li {{
            padding: 10px 0;
            padding-left: 30px;
            position: relative;
        }}
        .insights li:before {{
            content: "✓";
            position: absolute;
            left: 0;
            color: #06A77D;
            font-weight: bold;
            font-size: 18px;
        }}
        .attachments {{
            background: #e8f4f8;
            padding: 15px;
            border-radius: 5px;
            margin-top: 20px;
        }}
        .attachments ul {{
            margin: 10px 0;
            padding-left: 20px;
        }}
        .footer {{
            background: #2e5090;
            color: white;
            padding: 20px;
            text-align: center;
            border-radius: 0 0 10px 10px;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>📊 Database Analysis Report</h1>
        <p style="margin: 5px 0 0 0; font-size: 14px;">Automated Intelligence Report</p>
    </div>
    
    <div class="content">
        <p style="font-size: 16px; margin-top: 0;">Dear Recipient,</p>
        <p>Please find below the comprehensive automated database analysis report generated by our intelligent analysis system{' powered by Google Gemini AI' if ai_summary else ''}.</p>
        
        {f'''<div class="section">
            <h2>🤖 AI Executive Summary</h2>
            <p style="font-style: italic; background: #f0f7ff; padding: 15px; border-left: 4px solid #1f4788; border-radius: 5px;">
                {ai_summary}
            </p>
        </div>''' if ai_summary else ''}
        
        <div class="section">
            <h2>📈 Database Summary</h2>
            {summary_section}
        </div>
        
        <div class="section">
            <h2>💡 Key Business Insights</h2>
            <ul class="insights">
                {insights_html}
            </ul>
        </div>
        
        {f'''<div class="section">
            <h2>🎯 AI Strategic Recommendations</h2>
            <ul class="insights">
                {''.join([f'<li>{insight}</li>' for insight in ai_insights])}
            </ul>
        </div>''' if ai_insights else ''}
        
        <div class="attachments">
            <h3 style="margin-top: 0; color: #1f4788;">📎 Attached Documents</h3>
            <p><strong>This email includes:</strong></p>
            <ul>
                <li><strong>database_analysis_report.pdf</strong> - Comprehensive summary report with AI-powered insights and visualizations</li>
                <li><strong>Visualization Charts</strong> - {len(chart_paths)} professional data visualization images</li>
            </ul>
            <p style="margin-bottom: 0; font-size: 13px; color: #666;">
                <em>The PDF report provides a concise executive summary with the most important findings and AI-generated strategic insights.</em>
            </p>
        </div>
        
        <p style="margin-top: 30px;">If you have any questions or need further analysis, please don't hesitate to reach out.</p>
    </div>
    
    <div class="footer">
        <strong>{team_name}</strong><br>
        AI CODEFIX 2025 - Database Insights Agent<br>
        <small>Automated Report Generation System</small>
    </div>
</body>
</html>"""
        
        # Plain text version (fallback)
        text_part = MIMEText(body, 'plain')
        html_part = MIMEText(html_body, 'html')
        
        msg.attach(text_part)
        msg.attach(html_part)
        
        # Attach PDF report
        if os.path.exists(pdf_path):
            with open(pdf_path, 'rb') as f:
                part = MIMEBase('application', 'pdf')
                part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header('Content-Disposition', f'attachment; filename="{os.path.basename(pdf_path)}"')
                msg.attach(part)
                print(f"  ✓ Attached: {os.path.basename(pdf_path)}")
        
        # Attach charts
        for chart_path in chart_paths:
            if os.path.exists(chart_path):
                with open(chart_path, 'rb') as f:
                    part = MIMEBase('image', 'png')
                    part.set_payload(f.read())
                    encoders.encode_base64(part)
                    part.add_header('Content-Disposition', f'attachment; filename="{os.path.basename(chart_path)}"')
                    msg.attach(part)
                    print(f"  ✓ Attached: {os.path.basename(chart_path)}")
        
        # Send email
        try:
            print(f"\n📤 Sending email to {recipient_email}...")
            server = smtplib.SMTP(self.smtp_server, self.smtp_port)
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(msg)
            server.quit()
            print("  ✅ Email sent successfully!")
            print(f"  📧 Recipient: {recipient_email}")
            print(f"  📄 Attachments: 1 PDF + {len(chart_paths)} charts")
            return True
        except Exception as e:
            print(f"  ❌ Error sending email: {e}")
            print("  ℹ Report saved locally in 'output' folder")
            return False


def find_database():
    """Auto-detect database file - checks data.db first, then sales_agent.db"""
    import os
    
    # Check data.db first
    if os.path.exists('data.db'):
        try:
            conn = sqlite3.connect('data.db')
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()
            conn.close()
            if len(tables) > 0:
                print(f"✓ Found database: data.db with {len(tables)} tables")
                return 'data.db'
        except:
            pass
    
    # Check sales_agent.db if data.db has no data
    if os.path.exists('sales_agent.db'):
        try:
            conn = sqlite3.connect('sales_agent.db')
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()
            conn.close()
            if len(tables) > 0:
                print(f"✓ Found database: sales_agent.db with {len(tables)} tables")
                return 'sales_agent.db'
        except:
            pass
    
    return None


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Database Analysis and Reporting Tool')
    parser.add_argument('--db', default=None, help='Path to SQLite database file')
    parser.add_argument('--email', required=True, help='Recipient email address')
    parser.add_argument('--sender', default='sai.msrit.work@gmail.com', help='Sender email address')
    parser.add_argument('--password', default='iwurkcjtopqlhmde', help='Sender email password')
    parser.add_argument('--team', default='TensorAI Team', help='Team name')
    parser.add_argument('--smtp-server', default='smtp.gmail.com', help='SMTP server')
    parser.add_argument('--smtp-port', type=int, default=587, help='SMTP port')
    parser.add_argument('--gemini-api-key', default='AIzaSyA2ArlT5pFPwkWdAuXVxMgH8X_yTOfYY64', help='Gemini API key for AI insights')
    
    args = parser.parse_args()
    
    # Auto-detect database if not specified
    if args.db is None:
        args.db = find_database()
        if args.db is None:
            print("❌ Error: No database file found. Please provide --db or ensure data.db/sales_agent.db exists.")
            return
    
    print("=" * 60)
    print("  DATABASE INSIGHTS AGENT - AI CODEFIX 2025")
    print("=" * 60)
    
    # Initialize analyzer with Gemini API
    analyzer = DatabaseAnalyzer(args.db, gemini_api_key=args.gemini_api_key)
    
    # Connect to database
    if not analyzer.connect():
        return
    
    # Discover schema
    analyzer.discover_schema()
    
    # Analyze data
    insights = analyzer.analyze_data()
    
    # Generate AI insights
    analyzer.generate_ai_insights()
    
    # Create visualizations
    chart_paths = analyzer.create_visualizations()
    
    # Generate PDF report
    pdf_path = analyzer.generate_pdf_report()
    
    # Close database
    analyzer.close()
    
    # Prepare email
    subject = f"Database Analysis Report - {args.team}"
    
    body = f"""Dear Recipient,

Please find the automated database analysis report below.

=== DATABASE SUMMARY ===
- Total Tables: {len(analyzer.tables)}
- Total Records: {analyzer.total_records}
- Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

=== KEY INSIGHTS ===
"""
    
    for i, insight in enumerate(insights[:5], 1):
        body += f"{i}. {insight}\n"
    
    body += f"""
=== ATTACHMENTS ===
- PDF Report: database_analysis_report.pdf (Professional business report with visualizations)
- Charts: {len(chart_paths)} visualization files

The comprehensive PDF report includes:
• Executive Summary
• Database Overview
• Detailed Table Analysis
• Professional Data Visualizations
• Statistical Insights and Recommendations

Best regards,
{args.team}
AI CODEFIX 2025
"""
    
    # Send email (if credentials provided)
    if args.sender and args.password:
        email_sender = EmailSender(args.smtp_server, args.smtp_port)
        email_sender.send_report(
            args.sender, 
            args.password, 
            args.email,
            subject,
            body,
            pdf_path,
            chart_paths,
            args.team,
            analyzer  # Pass analyzer for AI insights
        )
    else:
        print("\n⚠ Email credentials not provided. Report saved locally.")
        print(f"📁 Output directory: {analyzer.output_dir}")
        print(f"📄 PDF Report: {pdf_path}")
        print(f"📊 Charts: {len(chart_paths)} files")
        print("\nEmail preview:")
        print("-" * 60)
        print(f"To: {args.email}")
        print(f"Subject: {subject}")
        print(body)
        print("-" * 60)
    
    print("\n" + "=" * 60)
    print("  ✓ ANALYSIS COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
