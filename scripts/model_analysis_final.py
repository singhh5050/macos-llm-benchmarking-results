#!/usr/bin/env python3
"""
Complete Model Performance Analysis Script
Generates all publication-ready visualizations for model comparison paper

Creates:
1. TTFT comparison with error bars
2. Prefill TPS comparison with error bars  
3. Decode TPS comparison with error bars
4. Combined basic comparison
5. Prefill vs Decode scatter plot
6. Coefficient of variation heatmap
7. TTFT consistency over time (rolling average)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality style with normal fonts
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.titlesize': 16,
    'font.family': 'sans-serif'  # Normal font
})

def load_and_clean_data(data_dir="../data"):
    """Load and clean all model data"""
    data_dir = Path(__file__).parent / data_dir
    
    model_files = {
        'Gemma': 'gemma_combined.csv',
        'Llama': 'llama_combined.csv', 
        'Phi3': 'phi3_combined.csv',
        'Qwen': 'qwen_combined.csv'
    }
    
    all_data = []
    print("Loading model data...")
    
    for model_name, filename in model_files.items():
        file_path = data_dir / filename
        if file_path.exists():
            print(f"  Loading {model_name}...")
            df = pd.read_csv(file_path)
            df['Model'] = model_name
            all_data.append(df)
        else:
            print(f"  Warning: {filename} not found")
    
    if not all_data:
        return None
    
    combined_data = pd.concat(all_data, ignore_index=True)
    print(f"Combined dataset: {len(combined_data)} records")
    
    # Clean outliers (beyond 3 standard deviations)
    numeric_cols = ['Time_to_First_Token_ms', 'Prefill_Speed_tps', 'Decode_Speed_tps']
    
    for col in numeric_cols:
        if col in combined_data.columns:
            mean_val = combined_data[col].mean()
            std_val = combined_data[col].std()
            mask = np.abs(combined_data[col] - mean_val) <= 3 * std_val
            combined_data = combined_data[mask]
    
    print(f"After cleaning: {len(combined_data)} records")
    return combined_data

def create_basic_comparison_plots(data, save_plots=True):
    """Create the basic comparison plots with error bars (no value labels)"""
    
    # Define metrics and their properties
    metrics = [
        {
            'column': 'Time_to_First_Token_ms',
            'title': 'Time to First Token (TTFT) by Model',
            'ylabel': 'Time to First Token (ms)',
            'filename': 'ttft_comparison.png',
            'color': '#e74c3c'
        },
        {
            'column': 'Prefill_Speed_tps',
            'title': 'Prefill Throughput by Model',
            'ylabel': 'Prefill Speed (tokens/sec)',
            'filename': 'prefill_tps_comparison.png',
            'color': '#3498db'
        },
        {
            'column': 'Decode_Speed_tps',
            'title': 'Decode Throughput by Model',
            'ylabel': 'Decode Speed (tokens/sec)',
            'filename': 'decode_tps_comparison.png',
            'color': '#2ecc71'
        },
        {
            'column': 'Total_Latency_ms',
            'title': 'Total Latency by Model',
            'ylabel': 'Total Latency (ms)',
            'filename': 'total_latency_comparison.png',
            'color': '#9b59b6'
        },
        {
            'column': 'Total_Tokens',
            'title': 'Total Tokens by Model (Capped at 512)',
            'ylabel': 'Total Tokens',
            'filename': 'total_tokens_comparison.png',
            'color': '#f39c12'
        }
    ]
    
    # Create individual plots
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Calculate statistics for each model
        stats = data.groupby('Model')[metric['column']].agg([
            'mean', 'std', 'count',
            lambda x: x.quantile(0.25),  # Q1
            lambda x: x.quantile(0.75),  # Q3
        ]).reset_index()
        stats.columns = ['Model', 'mean', 'std', 'count', 'q25', 'q75']
        
        # Calculate standard error
        stats['se'] = stats['std'] / np.sqrt(stats['count'])
        
        # Create bar plot with error bars (no value labels)
        x_pos = np.arange(len(stats))
        bars = ax.bar(x_pos, stats['mean'], 
                     yerr=stats['std'],  # Using standard deviation as error bars
                     capsize=5,
                     color=metric['color'],
                     alpha=0.7,
                     edgecolor='black',
                     linewidth=1)
        
        # Customize plot
        ax.set_xlabel('Model', fontweight='bold')
        ax.set_ylabel(metric['ylabel'], fontweight='bold')
        ax.set_title(metric['title'], fontweight='bold', pad=20)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(stats['Model'])
        
        # Add grid
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
        
        # Improve layout
        plt.tight_layout()
        
        # Save plot
        if save_plots:
            output_path = Path(__file__).parent / "../figures" / metric['filename']
            plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            print(f"Saved: figures/{metric['filename']}")
        
        plt.show()

def create_additional_plots(data, save_plots=True):
    """Create additional visualizations: scatter plot, CV heatmap, and TTFT consistency"""
    
    # 1. Prefill vs Decode Speed Scatter Plot (using seaborn for nice default colors)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.scatterplot(data=data, x='Prefill_Speed_tps', y='Decode_Speed_tps',
                   hue='Model', alpha=0.6, ax=ax)
    ax.set_title('Prefill vs Decode Speed', fontsize=12, fontweight='bold')
    ax.set_xlabel('Prefill Speed (tokens/sec)')
    ax.set_ylabel('Decode Speed (tokens/sec)')
    
    plt.tight_layout()
    if save_plots:
        output_path = Path(__file__).parent / "../figures/prefill_vs_decode_scatter.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print("Saved: figures/prefill_vs_decode_scatter.png")
    plt.show()
    
    # 2. Coefficient of Variation Heatmap (using seaborn default settings)
    cv_data = []
    metrics = ['Time_to_First_Token_ms', 'Prefill_Speed_tps', 'Decode_Speed_tps']
    
    for model in data['Model'].unique():
        model_data = data[data['Model'] == model]
        for metric in metrics:
            if metric in model_data.columns:
                values = model_data[metric].dropna()
                cv = values.std() / values.mean() if values.mean() != 0 else 0
                cv_data.append({'Model': model, 'Metric': metric, 'CV': cv})
    
    cv_df = pd.DataFrame(cv_data)
    
    # CV heatmap using seaborn
    fig, ax = plt.subplots(figsize=(8, 6))
    cv_pivot = cv_df.pivot(index='Model', columns='Metric', values='CV')
    sns.heatmap(cv_pivot, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax)
    ax.set_title('Coefficient of Variation (Stability)\nLower = More Stable', 
                fontweight='bold')
    
    plt.tight_layout()
    if save_plots:
        output_path = Path(__file__).parent / "../figures/coefficient_variation_heatmap.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print("Saved: figures/coefficient_variation_heatmap.png")
    plt.show()
    
    # 3. TTFT Consistency Over Time (with rolling average for readability)
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Check if timestamp data is available
    if 'Timestamp' in data.columns:
        data['Timestamp'] = pd.to_datetime(data['Timestamp'])
        
        for model in data['Model'].unique():
            model_data = data[data['Model'] == model].copy()
            model_data_sorted = model_data.sort_values('Timestamp')
            
            # Rolling average of TTFT
            window_size = max(10, len(model_data_sorted) // 20)
            rolling_mean = model_data_sorted['Time_to_First_Token_ms'].rolling(
                window=window_size, center=True).mean()
            
            ax.plot(range(len(rolling_mean)), rolling_mean, 
                   label=model, linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Sample Order (Chronological)', fontweight='bold')
        ax.set_ylabel('Time to First Token (ms)', fontweight='bold')
        ax.set_title('TTFT Consistency Over Time (Rolling Average)', fontweight='bold', pad=20)
        ax.legend()
        ax.grid(True)
        
    else:
        # If no timestamp, use sample order
        for model in data['Model'].unique():
            model_data = data[data['Model'] == model].reset_index(drop=True)
            
            # Rolling average
            window_size = max(10, len(model_data) // 20)
            rolling_mean = model_data['Time_to_First_Token_ms'].rolling(
                window=window_size, center=True).mean()
            
            ax.plot(range(len(rolling_mean)), rolling_mean, 
                   label=model, linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Sample Order', fontweight='bold')
        ax.set_ylabel('Time to First Token (ms)', fontweight='bold')
        ax.set_title('TTFT Consistency Over Sample Order (Rolling Average)', fontweight='bold', pad=20)
        ax.legend()
        ax.grid(True)
    
    plt.tight_layout()
    if save_plots:
        output_path = Path(__file__).parent / "../figures/ttft_consistency_over_time.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print("Saved: figures/ttft_consistency_over_time.png")
    plt.show()

def create_summary_table(data, save_table=True):
    """Create and save final summary table with key metrics"""
    
    # Define metrics we care about (displayed in figures)
    metrics = [
        'Time_to_First_Token_ms',
        'Prefill_Speed_tps', 
        'Decode_Speed_tps',
        'Total_Latency_ms',
        'Total_Tokens'
    ]
    
    # Calculate summary statistics
    summary_data = []
    
    for model in sorted(data['Model'].unique()):
        model_data = data[data['Model'] == model]
        row = {'Model': model}
        
        for metric in metrics:
            if metric in model_data.columns:
                values = model_data[metric].dropna()
                row[f'{metric}_mean'] = values.mean()
                row[f'{metric}_std'] = values.std()
        
        summary_data.append(row)
    
    # Create DataFrame
    summary_df = pd.DataFrame(summary_data)
    
    # Create a nicely formatted table for display
    print("\n" + "="*100)
    print("FINAL SUMMARY TABLE - KEY PERFORMANCE METRICS")
    print("="*100)
    
    # Print header
    print(f"{'Model':<8} | {'TTFT (ms)':<12} | {'Prefill TPS':<12} | {'Decode TPS':<11} | {'Total Lat (ms)':<14} | {'Total Tokens':<12}")
    print("-" * 100)
    
    # Print data rows
    for _, row in summary_df.iterrows():
        model = row['Model']
        ttft_mean = row.get('Time_to_First_Token_ms_mean', 0)
        ttft_std = row.get('Time_to_First_Token_ms_std', 0)
        prefill_mean = row.get('Prefill_Speed_tps_mean', 0)
        prefill_std = row.get('Prefill_Speed_tps_std', 0)
        decode_mean = row.get('Decode_Speed_tps_mean', 0)
        decode_std = row.get('Decode_Speed_tps_std', 0)
        latency_mean = row.get('Total_Latency_ms_mean', 0)
        latency_std = row.get('Total_Latency_ms_std', 0)
        tokens_mean = row.get('Total_Tokens_mean', 0)
        tokens_std = row.get('Total_Tokens_std', 0)
        
        print(f"{model:<8} | {ttft_mean:6.1f}±{ttft_std:4.0f} | {prefill_mean:6.1f}±{prefill_std:4.0f} | {decode_mean:5.1f}±{decode_std:4.1f} | {latency_mean:7.0f}±{latency_std:5.0f} | {tokens_mean:6.1f}±{tokens_std:4.1f}")
    
    # Save to CSV
    if save_table:
        # Create a clean version for CSV
        clean_summary = []
        for model in sorted(data['Model'].unique()):
            model_data = data[data['Model'] == model]
            row = {'Model': model}
            
            for metric in metrics:
                if metric in model_data.columns:
                    values = model_data[metric].dropna()
                    # Clean metric names for CSV
                    clean_name = metric.replace('_ms', ' (ms)').replace('_tps', ' (TPS)').replace('_', ' ').title()
                    row[f'{clean_name} - Mean'] = round(values.mean(), 2)
                    row[f'{clean_name} - Std Dev'] = round(values.std(), 2)
            
            clean_summary.append(row)
        
        clean_df = pd.DataFrame(clean_summary)
        output_path = Path(__file__).parent / "../results/model_performance_summary_table.csv"
        clean_df.to_csv(output_path, index=False)
        print(f"\nSummary table saved to: results/model_performance_summary_table.csv")
    
    return summary_df

def main():
    """Main execution function"""
    print("Complete Model Performance Analysis")
    print("="*50)
    
    # Load data
    data = load_and_clean_data()
    if data is None:
        print("Error: No data could be loaded!")
        return
    
    # Create basic comparison plots
    print("\nGenerating basic comparison plots...")
    create_basic_comparison_plots(data, save_plots=True)
    
    # Create additional visualizations
    print("\nGenerating additional visualizations...")
    create_additional_plots(data, save_plots=True)
    
    # Create summary table
    print("\nGenerating final summary table...")
    create_summary_table(data, save_table=True)
    
    print("\n" + "="*50)
    print("Analysis complete!")
    print("\nGenerated files:")
    print("Performance Comparisons:")
    print("  - figures/ttft_comparison.png")
    print("  - figures/prefill_tps_comparison.png") 
    print("  - figures/decode_tps_comparison.png")
    print("  - figures/total_latency_comparison.png")
    print("  - figures/total_tokens_comparison.png")
    print("Additional Visualizations:")
    print("  - figures/prefill_vs_decode_scatter.png")
    print("  - figures/coefficient_variation_heatmap.png")
    print("  - figures/ttft_consistency_over_time.png")
    print("Summary:")
    print("  - results/model_performance_summary_table.csv")

if __name__ == "__main__":
    main()
