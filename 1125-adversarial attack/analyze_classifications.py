#!/usr/bin/env python3
"""
Analyze and visualize correctly classified vs misclassified samples
from adversarial attack experiment results.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

# Add current directory to path
sys.path.insert(0, '.')
from exp.utility import read_yaml

def analyze_results(yaml_file):
    """Analyze YAML results file and extract classification information."""
    data = read_yaml(yaml_file)
    
    print("=" * 60)
    print("CLASSIFICATION ANALYSIS")
    print("=" * 60)
    
    # Extract experiment info
    exp = data['experiment']
    print(f"\nExperiment: {exp['name']}")
    print(f"Dataset: {exp['dataset']}")
    print(f"Classifier: {data['classifier']['name']}")
    print(f"Attack: {data['attack']['name']}")
    print(f"K-folds: {exp['k_folds']}")
    
    # Extract fold results
    folds = data['folds']
    n_folds = len(folds['accuracy'])
    
    print(f"\n{'Fold':<8} {'Accuracy':<12} {'Evasions':<12} {'Correct':<12} {'Incorrect':<12}")
    print("-" * 60)
    
    results = []
    for i in range(n_folds):
        accuracy = folds['accuracy'][i] * 100
        evasions = folds['n_evasions'][i]
        total = folds['n_records'][i]
        
        # Calculate correct and incorrect classifications
        correct = int(total * accuracy / 100)
        incorrect = total - correct
        
        results.append({
            'fold': i + 1,
            'accuracy': accuracy,
            'total': total,
            'correct': correct,
            'incorrect': incorrect,
            'evasions': evasions
        })
        
        print(f"{i+1:<8} {accuracy:<12.2f} {evasions:<12} {correct:<12} {incorrect:<12}")
    
    # Average results
    avg_acc = np.mean([r['accuracy'] for r in results])
    avg_correct = np.mean([r['correct'] for r in results])
    avg_incorrect = np.mean([r['incorrect'] for r in results])
    avg_evasions = np.mean([r['evasions'] for r in results])
    avg_total = np.mean([r['total'] for r in results])
    
    print("-" * 60)
    print(f"{'AVERAGE':<8} {avg_acc:<12.2f} {avg_evasions:<12.1f} {avg_correct:<12.1f} {avg_incorrect:<12.1f}")
    print("=" * 60)
    
    return results, data

def create_visualization(results, data, output_file='result/plots/classification_analysis.png'):
    """Create visualization comparing correct vs incorrect classifications."""
    # Prepare data
    folds = [r['fold'] for r in results]
    correct = [r['correct'] for r in results]
    incorrect = [r['incorrect'] for r in results]
    evasions = [r['evasions'] for r in results]
    
    # Calculate percentages
    total = results[0]['total']
    correct_pct = [c / total * 100 for c in correct]
    incorrect_pct = [i / total * 100 for i in incorrect]
    evasion_pct = [e / total * 100 for e in evasions]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Classification Analysis: {data["experiment"]["name"]}', 
                 fontsize=16, fontweight='bold')
    
    # Plot 1: Bar chart - Correct vs Incorrect by Fold
    ax1 = axes[0, 0]
    x = np.arange(len(folds))
    width = 0.35
    ax1.bar(x - width/2, correct, width, label='Correctly Classified', color='#2ecc71', alpha=0.8)
    ax1.bar(x + width/2, incorrect, width, label='Incorrectly Classified', color='#e74c3c', alpha=0.8)
    ax1.set_xlabel('Fold', fontweight='bold')
    ax1.set_ylabel('Number of Samples', fontweight='bold')
    ax1.set_title('Correct vs Incorrect Classifications by Fold', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Fold {f}' for f in folds])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: Stacked bar chart - Breakdown by category
    ax2 = axes[0, 1]
    categories = ['Correct', 'Incorrect', 'Evasive']
    bottom_correct = np.array(correct)
    bottom_incorrect = bottom_correct + np.array(incorrect)
    
    ax2.bar(folds, correct, label='Correctly Classified', color='#2ecc71', alpha=0.8)
    ax2.bar(folds, incorrect, bottom=bottom_correct, label='Incorrectly Classified', 
            color='#e74c3c', alpha=0.8)
    ax2.bar(folds, evasions, bottom=bottom_incorrect, label='Evasive (Successful Attack)', 
            color='#f39c12', alpha=0.8)
    ax2.set_xlabel('Fold', fontweight='bold')
    ax2.set_ylabel('Number of Samples', fontweight='bold')
    ax2.set_title('Classification Breakdown: Correct, Incorrect & Evasive', fontweight='bold')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # Plot 3: Percentage pie chart (average across folds)
    ax3 = axes[1, 0]
    avg_correct = np.mean(correct_pct)
    avg_incorrect = np.mean(incorrect_pct)
    avg_evasion = np.mean(evasion_pct)
    
    # Note: Evasions are a subset of incorrect, so we adjust
    # Show original correct/incorrect, with evasions as annotation
    sizes = [avg_correct, avg_incorrect]
    colors_pie = ['#2ecc71', '#e74c3c']
    labels_pie = [f'Correctly Classified\n{avg_correct:.1f}%', 
                  f'Incorrectly Classified\n{avg_incorrect:.1f}%']
    
    wedges, texts, autotexts = ax3.pie(sizes, labels=labels_pie, colors=colors_pie,
                                        autopct='%1.1f%%', startangle=90)
    ax3.set_title(f'Average Classification Distribution\n(Evasion Rate: {avg_evasion:.1f}%)', 
                  fontweight='bold')
    
    # Plot 4: Accuracy trend across folds
    ax4 = axes[1, 1]
    accuracies = [r['accuracy'] for r in results]
    ax4.plot(folds, accuracies, marker='o', linewidth=2, markersize=8, 
             color='#3498db', label='Accuracy')
    ax4.axhline(y=np.mean(accuracies), color='r', linestyle='--', 
                label=f'Average: {np.mean(accuracies):.2f}%')
    ax4.set_xlabel('Fold', fontweight='bold')
    ax4.set_ylabel('Accuracy (%)', fontweight='bold')
    ax4.set_title('Classification Accuracy Across Folds', fontweight='bold')
    ax4.legend()
    ax4.grid(alpha=0.3)
    ax4.set_ylim([min(accuracies) - 2, max(accuracies) + 2])
    
    plt.tight_layout()
    
    # Save figure
    import os
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {output_file}")
    plt.close()

def show_sample_breakdown(yaml_file):
    """Show detailed breakdown of what constitutes correct vs incorrect."""
    data = read_yaml(yaml_file)
    folds = data['folds']
    
    print("\n" + "=" * 60)
    print("DETAILED BREAKDOWN")
    print("=" * 60)
    
    print("\nWhat each category means:")
    print("  • Correctly Classified: Model correctly predicted the label")
    print("  • Incorrectly Classified: Model made wrong prediction")
    print("  • Evasive Samples: Attack successfully fooled the model")
    print("  • Valid Samples: Samples that satisfy constraints (if any)")
    
    print("\n" + "-" * 60)
    print("Percentage Breakdown (Average across all folds):")
    print("-" * 60)
    
    n_folds = len(folds['accuracy'])
    avg_acc = np.mean(folds['accuracy']) * 100
    avg_evasions = np.mean([e / r for e, r in zip(folds['n_evasions'], folds['n_records'])]) * 100
    
    print(f"  Correctly Classified:  {avg_acc:.2f}%")
    print(f"  Incorrectly Classified: {100 - avg_acc:.2f}%")
    print(f"  Successfully Evaded:    {avg_evasions:.2f}%")
    print(f"  Attack Success Rate:    {avg_evasions:.2f}%")
    
    print("\n" + "=" * 60)

if __name__ == '__main__':
    # Use the most recent result file
    import glob
    import os
    
    result_files = glob.glob('result/*.yaml')
    if not result_files:
        print("Error: No result files found in result/ directory")
        sys.exit(1)
    
    # Use most recent file
    latest_file = max(result_files, key=os.path.getctime)
    print(f"Analyzing: {latest_file}\n")
    
    # Analyze
    results, data = analyze_results(latest_file)
    show_sample_breakdown(latest_file)
    
    # Create visualization
    create_visualization(results, data)
    
    print("\n✓ Analysis complete!")


