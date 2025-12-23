"""
Edge Detection Comparative Study - Enhanced Version
Complete Manual Implementation with Dataset Processing
Includes: All Edge Filters, Morphological Operations (Opening/Closing), Hough Transform
"""

import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import ndimage

class EdgeDetectionStudy:
    """
    Professional edge detection study with complete manual implementation
    """
    
    def __init__(self, threshold=100, morphology_operation='closing'):
        """
        Initialize the study
        
        Args:
            threshold: Binary threshold value (default: 100)
            morphology_operation: 'closing', 'opening', or 'both' (default: 'closing')
        """
        self.threshold = threshold
        self.morphology_operation = morphology_operation
        self.results = {}
        
        print(f"\n{'='*80}")
        print("EDGE DETECTION COMPARATIVE STUDY - INITIALIZED")
        print(f"{'='*80}")
        print(f"Threshold: {self.threshold}")
        print(f"Morphology Operation: {self.morphology_operation.upper()}")
        print(f"{'='*80}\n")
    
    # ============================================
    # 1. IMAGE I/O
    # ============================================
    
    def load_image(self, image_path):
        """Load image using PIL"""
        img = Image.open(image_path)
        return np.array(img)
    
    def save_image(self, image_array, save_path):
        """Save numpy array as image"""
        img = Image.fromarray(image_array.astype(np.uint8))
        img.save(save_path)
        
    def rgb_to_grayscale(self, rgb_image):
        """Manual RGB to Grayscale conversion"""
        if len(rgb_image.shape) == 2:
            return rgb_image
        
        r, g, b = rgb_image[:,:,0], rgb_image[:,:,1], rgb_image[:,:,2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        return gray.astype(np.uint8)
    
    # ============================================
    # 2. GAUSSIAN FILTER (3×3 - Manual)
    # ============================================
    
    def apply_gaussian(self, image):
        """
        Manual Gaussian smoothing with 3×3 kernel
        """
        kernel = np.array([
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1]
        ], dtype=np.float64) / 16.0
        
        smoothed = ndimage.convolve(image.astype(float), kernel)
        return np.clip(smoothed, 0, 255).astype(np.uint8)
    
    # ============================================
    # 3. EDGE DETECTION FILTERS (All 3×3)
    # ============================================
    
    def apply_sobel(self, image):
        """
        Sobel filter - First-order gradient (3×3)
        """
        sobel_x = np.array([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]], dtype=np.float64)
        
        sobel_y = np.array([[-1, -2, -1],
                            [0, 0, 0],
                            [1, 2, 1]], dtype=np.float64)
        
        grad_x = ndimage.convolve(image.astype(float), sobel_x)
        grad_y = ndimage.convolve(image.astype(float), sobel_y)
        
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        gradient_magnitude = (gradient_magnitude / gradient_magnitude.max() * 255).astype(np.uint8)
        
        return gradient_magnitude
    
    def apply_prewitt(self, image):
        """
        Prewitt filter - First-order gradient (3×3)
        """
        prewitt_x = np.array([[-1, 0, 1],
                              [-1, 0, 1],
                              [-1, 0, 1]], dtype=np.float64)
        
        prewitt_y = np.array([[-1, -1, -1],
                              [0, 0, 0],
                              [1, 1, 1]], dtype=np.float64)
        
        grad_x = ndimage.convolve(image.astype(float), prewitt_x)
        grad_y = ndimage.convolve(image.astype(float), prewitt_y)
        
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        gradient_magnitude = (gradient_magnitude / gradient_magnitude.max() * 255).astype(np.uint8)
        
        return gradient_magnitude
    
    def apply_laplacian(self, image):
        """
        Laplacian filter - Second-order derivative (3×3)
        """
        kernel = np.array([[0, -1, 0],
                          [-1, 4, -1],
                          [0, -1, 0]], dtype=np.float64)
        
        result = ndimage.convolve(image.astype(float), kernel)
        result = np.abs(result)
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def apply_roberts(self, image):
        """
        Roberts Cross filter - 2×2 kernel (smallest)
        """
        h, w = image.shape
        output = np.zeros((h, w), dtype=np.float64)
        
        for i in range(h-1):
            for j in range(w-1):
                gx = float(image[i, j]) - float(image[i+1, j+1])
                gy = float(image[i, j+1]) - float(image[i+1, j])
                output[i, j] = np.sqrt(gx**2 + gy**2)
        
        return np.clip(output, 0, 255).astype(np.uint8)
    
    # ============================================
    # 4. THRESHOLDING
    # ============================================
    
    def apply_threshold(self, image):
        """Manual binary thresholding"""
        binary = np.zeros_like(image, dtype=np.uint8)
        binary[image > self.threshold] = 255
        return binary
    
    # ============================================
    # 5. MORPHOLOGICAL OPERATIONS (3×3)
    # ============================================
    
    def dilate(self, image):
        """Manual dilation with 3×3 structuring element"""
        h, w = image.shape
        output = np.zeros_like(image)
        
        for i in range(1, h-1):
            for j in range(1, w-1):
                neighborhood = image[i-1:i+2, j-1:j+2]
                output[i, j] = np.max(neighborhood)
        
        return output
    
    def erode(self, image):
        """Manual erosion with 3×3 structuring element"""
        h, w = image.shape
        output = np.zeros_like(image)
        
        for i in range(1, h-1):
            for j in range(1, w-1):
                neighborhood = image[i-1:i+2, j-1:j+2]
                output[i, j] = np.min(neighborhood)
        
        return output
    
    def closing(self, image):
        """
        Morphological Closing: Dilation → Erosion
        Use for: Closing small holes and gaps in edges
        """
        dilated = self.dilate(image)
        closed = self.erode(dilated)
        return closed
    
    def opening(self, image):
        """
        Morphological Opening: Erosion → Dilation
        Use for: Removing small noise and isolated pixels
        """
        eroded = self.erode(image)
        opened = self.dilate(eroded)
        return opened
    
    def apply_morphology(self, image):
        """
        Apply morphological operation based on user choice
        """
        if self.morphology_operation == 'closing':
            return self.closing(image)
        elif self.morphology_operation == 'opening':
            return self.opening(image)
        elif self.morphology_operation == 'both':
            # Apply both: opening first (remove noise), then closing (fill gaps)
            opened = self.opening(image)
            closed = self.closing(opened)
            return closed
        else:
            return image
    
    # ============================================
    # 6. HOUGH TRANSFORM (Manual Implementation)
    # ============================================
    
    def hough_transform(self, binary_image):
        """
        Manual Hough Transform implementation for line detection
        Returns: accumulator, thetas, rhos
        """
        height, width = binary_image.shape
        diag_len = int(np.sqrt(height**2 + width**2))
        
        thetas = np.deg2rad(np.arange(-90, 90, 1))
        rhos = np.linspace(-diag_len, diag_len, 2 * diag_len)
        
        accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.uint64)
        
        y_idxs, x_idxs = np.nonzero(binary_image)
        
        for x, y in zip(x_idxs, y_idxs):
            for theta_idx, theta in enumerate(thetas):
                rho = x * np.cos(theta) + y * np.sin(theta)
                rho_idx = np.argmin(np.abs(rhos - rho))
                accumulator[rho_idx, theta_idx] += 1
        
        return accumulator, thetas, rhos
    
    def detect_lines(self, accumulator, thetas, rhos, threshold=80, num_lines=10):
        """
        Extract lines from Hough accumulator
        Returns: list of (rho, theta) pairs
        """
        lines = []
        acc_copy = accumulator.copy()
        
        for _ in range(num_lines):
            idx = np.argmax(acc_copy)
            rho_idx, theta_idx = np.unravel_index(idx, acc_copy.shape)
            
            if acc_copy[rho_idx, theta_idx] < threshold:
                break
            
            rho = rhos[rho_idx]
            theta = thetas[theta_idx]
            lines.append((rho, theta))
            
            # Suppress nearby peaks
            rho_start = max(0, rho_idx - 10)
            rho_end = min(len(rhos), rho_idx + 10)
            theta_start = max(0, theta_idx - 5)
            theta_end = min(len(thetas), theta_idx + 5)
            
            acc_copy[rho_start:rho_end, theta_start:theta_end] = 0
        
        return lines
    
    def draw_lines_on_image(self, image, lines):
        """
        Draw detected lines on image
        """
        if len(image.shape) == 2:
            # Convert grayscale to RGB for colored lines
            result = np.stack([image, image, image], axis=2)
        else:
            result = image.copy()
        
        for rho, theta in lines:
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            
            x1 = int(x0 + 2000 * (-b))
            y1 = int(y0 + 2000 * (a))
            x2 = int(x0 - 2000 * (-b))
            y2 = int(y0 - 2000 * (a))
            
            # Draw line manually
            h, w = result.shape[:2]
            y_coords = np.linspace(y1, y2, num=3000).astype(int)
            x_coords = np.linspace(x1, x2, num=3000).astype(int)
            
            # Filter valid coordinates
            valid = (x_coords >= 0) & (x_coords < w) & (y_coords >= 0) & (y_coords < h)
            x_coords = x_coords[valid]
            y_coords = y_coords[valid]
            
            # Draw red line
            result[y_coords, x_coords] = [255, 0, 0]
        
        return result
    
    # ============================================
    # 7. COMPLETE PROCESSING PIPELINE
    # ============================================
    
    def process_single_image(self, image_path, filter_name):
        """
        Complete processing pipeline for one image
        
        Pipeline:
        1. Load → Grayscale
        2. Gaussian Smoothing (3×3)
        3. Edge Detection Filter
        4. Thresholding
        5. Morphology (Closing/Opening/Both)
        6. Hough Transform
        
        Args:
            image_path: Path to image
            filter_name: 'sobel', 'prewitt', 'laplacian', 'roberts'
        """
        # Load and convert to grayscale
        image = self.load_image(image_path)
        gray = self.rgb_to_grayscale(image)
        
        # Apply Gaussian smoothing
        smoothed = self.apply_gaussian(gray)
        
        # Apply edge detection filter
        filters = {
            'sobel': self.apply_sobel,
            'prewitt': self.apply_prewitt,
            'laplacian': self.apply_laplacian,
            'roberts': self.apply_roberts
        }
        edges = filters[filter_name](smoothed)
        
        # Apply threshold
        binary = self.apply_threshold(edges)
        
        # Apply morphology
        morphed = self.apply_morphology(binary)
        
        # Hough transform
        accumulator, thetas, rhos = self.hough_transform(morphed)
        lines = self.detect_lines(accumulator, thetas, rhos, threshold=80, num_lines=15)
        
        # Draw lines on original
        result_with_lines = self.draw_lines_on_image(gray, lines)
        
        return {
            'original': gray,
            'smoothed': smoothed,
            'edges': edges,
            'binary': binary,
            'morphed': morphed,
            'accumulator': accumulator,
            'lines': lines,
            'result_with_lines': result_with_lines,
            'num_lines': len(lines),
            'filter': filter_name
        }
    
    # ============================================
    # 8. DATASET PROCESSING
    # ============================================
    
    def process_dataset(self, dataset_path, output_path='results'):
        """
        Process entire dataset with all filters
        """
        os.makedirs(output_path, exist_ok=True)
        
        filters = ['sobel', 'prewitt', 'laplacian', 'roberts']
        
        # Get all images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(dataset_path).glob(f'*{ext}'))
            image_files.extend(Path(dataset_path).glob(f'*{ext.upper()}'))
        
        print(f"\n{'='*80}")
        print(f"PROCESSING DATASET: {len(image_files)} images found")
        print(f"Morphology Operation: {self.morphology_operation.upper()}")
        print(f"{'='*80}\n")
        
        # Store statistics
        dataset_stats = {
            filter_name: {
                'total_lines': 0, 
                'count': 0,
                'avg_edges': 0,
                'images': []
            } for filter_name in filters
        }
        
        # Process each image
        for idx, image_path in enumerate(image_files):
            image_name = image_path.stem
            print(f"[{idx+1}/{len(image_files)}] Processing: {image_path.name}")
            
            # Create output folder for this image
            image_output = os.path.join(output_path, image_name)
            os.makedirs(image_output, exist_ok=True)
            
            # Process with each filter
            for filter_name in filters:
                try:
                    result = self.process_single_image(str(image_path), filter_name)
                    
                    # Save results
                    self.save_image(result['edges'], 
                                  os.path.join(image_output, f'{filter_name}_edges.png'))
                    self.save_image(result['morphed'], 
                                  os.path.join(image_output, f'{filter_name}_final.png'))
                    self.save_image(result['result_with_lines'], 
                                  os.path.join(image_output, f'{filter_name}_lines.png'))
                    
                    # Update statistics
                    dataset_stats[filter_name]['total_lines'] += result['num_lines']
                    dataset_stats[filter_name]['count'] += 1
                    dataset_stats[filter_name]['images'].append(image_name)
                    
                except Exception as e:
                    print(f"  Error processing {image_path.name} with {filter_name}: {e}")
            
            print(f"  ✓ Saved to: {image_output}/\n")
        
        # Calculate and print statistics
        self.print_dataset_statistics(dataset_stats, output_path)
        
        return dataset_stats
    
    def print_dataset_statistics(self, dataset_stats, output_path):
        """Print and save dataset statistics"""
        filters = list(dataset_stats.keys())
        
        print(f"\n{'='*80}")
        print("DATASET STATISTICS")
        print(f"{'='*80}")
        print(f"{'Filter':<15} {'Avg Lines':<15} {'Images Processed':<20} {'Type':<15}")
        print(f"{'-'*80}")
        
        type_map = {
            'sobel': '1st Order',
            'prewitt': '1st Order',
            'laplacian': '2nd Order',
            'roberts': '1st Order'
        }
        
        for filter_name in filters:
            stats = dataset_stats[filter_name]
            avg_lines = stats['total_lines'] / stats['count'] if stats['count'] > 0 else 0
            print(f"{filter_name.capitalize():<15} {avg_lines:<15.2f} {stats['count']:<20} {type_map[filter_name]:<15}")
        
        print(f"{'='*80}\n")
        
        # Save statistics to file
        stats_file = os.path.join(output_path, 'dataset_statistics.txt')
        with open(stats_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("EDGE DETECTION DATASET STATISTICS\n")
            f.write("="*60 + "\n\n")
            f.write(f"Threshold Used: {self.threshold}\n")
            f.write(f"Morphology Operation: {self.morphology_operation.upper()}\n\n")
            f.write(f"{'Filter':<15} {'Avg Lines':<15} {'Type':<15}\n")
            f.write("-"*45 + "\n")
            
            for filter_name in filters:
                stats = dataset_stats[filter_name]
                avg_lines = stats['total_lines'] / stats['count'] if stats['count'] > 0 else 0
                f.write(f"{filter_name.capitalize():<15} {avg_lines:<15.2f} {type_map[filter_name]:<15}\n")
            
            f.write("\n" + "="*60 + "\n")
            f.write("ANALYSIS:\n")
            f.write("="*60 + "\n")
            f.write("• SOBEL: Best balance, robust to noise\n")
            f.write("• PREWITT: Simpler, slightly weaker than Sobel\n")
            f.write("• LAPLACIAN: Sensitive to noise, detects all directions\n")
            f.write("• ROBERTS: Smallest kernel, sharp but noisy\n\n")
            f.write(f"MORPHOLOGY ({self.morphology_operation.upper()}):\n")
            if self.morphology_operation == 'closing':
                f.write("  - Fills small holes and gaps in edges\n")
                f.write("  - Better edge continuity\n")
            elif self.morphology_operation == 'opening':
                f.write("  - Removes small noise and isolated pixels\n")
                f.write("  - Cleaner edges, may break continuity\n")
            else:
                f.write("  - Combines both: removes noise then fills gaps\n")
                f.write("  - Best overall result\n")
        
        print(f"Statistics saved to: {stats_file}")
    
    # ============================================
    # 9. VISUALIZATION
    # ============================================
    
    def visualize_single_image(self, image_path, save_path=None):
        """
        Visualize complete pipeline for all filters on one image
        """
        filters = ['sobel', 'prewitt', 'laplacian', 'roberts']
        
        fig, axes = plt.subplots(4, 5, figsize=(25, 20))
        fig.suptitle(f'Edge Detection Comparison - Morphology: {self.morphology_operation.upper()}', 
                     fontsize=18, fontweight='bold')
        
        for row, filter_name in enumerate(filters):
            result = self.process_single_image(image_path, filter_name)
            
            # Column 0: Original
            axes[row, 0].imshow(result['original'], cmap='gray')
            axes[row, 0].set_title(f'{filter_name.capitalize()} - Original')
            axes[row, 0].axis('off')
            
            # Column 1: Edges
            axes[row, 1].imshow(result['edges'], cmap='gray')
            axes[row, 1].set_title(f'Edge Detection')
            axes[row, 1].axis('off')
            
            # Column 2: Binary
            axes[row, 2].imshow(result['binary'], cmap='gray')
            axes[row, 2].set_title(f'Binary (Threshold={self.threshold})')
            axes[row, 2].axis('off')
            
            # Column 3: Morphology
            axes[row, 3].imshow(result['morphed'], cmap='gray')
            axes[row, 3].set_title(f'{self.morphology_operation.capitalize()}')
            axes[row, 3].axis('off')
            
            # Column 4: Lines detected
            axes[row, 4].imshow(result['result_with_lines'])
            axes[row, 4].set_title(f'Lines: {result["num_lines"]}')
            axes[row, 4].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        
        plt.show()
    
    def create_summary_report(self, dataset_stats, output_path='results'):
        """Create visual summary report"""
        filters = list(dataset_stats.keys())
        avg_lines = [dataset_stats[f]['total_lines'] / dataset_stats[f]['count'] 
                    for f in filters]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Dataset Analysis - Morphology: {self.morphology_operation.upper()}', 
                     fontsize=16, fontweight='bold')
        
        # Bar chart
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
        bars = ax1.bar(filters, avg_lines, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        ax1.set_xlabel('Filter Type', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Average Lines Detected', fontsize=12, fontweight='bold')
        ax1.set_title('Performance Comparison', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}',
                    ha='center', va='bottom', fontweight='bold')
        
        # Comparison table
        ax2.axis('tight')
        ax2.axis('off')
        
        table_data = [['Filter', 'Avg Lines', 'Type', 'Noise Sensitivity']]
        noise_map = {'laplacian': 'High', 'roberts': 'High', 
                    'sobel': 'Medium', 'prewitt': 'Medium'}
        type_map = {'laplacian': '2nd Order', 'roberts': '1st Order',
                   'sobel': '1st Order', 'prewitt': '1st Order'}
        
        for f, avg in zip(filters, avg_lines):
            table_data.append([
                f.capitalize(),
                f'{avg:.1f}',
                type_map[f],
                noise_map[f]
            ])
        
        table = ax2.table(cellText=table_data, cellLoc='center', loc='center',
                         colWidths=[0.25, 0.25, 0.25, 0.25])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)
        
        # Style header
        for i in range(4):
            table[(0, i)].set_facecolor('#2c3e50')
            table[(0, i)].set_text_props(weight='bold', color='white', size=12)
        
        # Alternate row colors
        for i in range(1, 5):
            for j in range(4):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#ecf0f1')
                table[(i, j)].set_text_props(size=10)
        
        plt.tight_layout()
        
        save_path = os.path.join(output_path, 'summary_report.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nSummary report saved to: {save_path}")
        plt.show()


# ============================================
# 10. MAIN EXECUTION
# ============================================

def main():
    """
    Main execution with examples
    """
    print("\n" + "="*80)
    print("EDGE DETECTION COMPARATIVE STUDY")
    print("Complete Manual Implementation with Dataset Processing")
    print("="*80 + "\n")
    
    # Example 1: Process with CLOSING (fills gaps)
    print("EXAMPLE 1: Using CLOSING operation")
    print("-" * 40)
    study_closing = EdgeDetectionStudy(threshold=100, morphology_operation='closing')
    
    # Example 2: Process with OPENING (removes noise)
    print("\nEXAMPLE 2: Using OPENING operation")
    print("-" * 40)
    study_opening = EdgeDetectionStudy(threshold=100, morphology_operation='opening')
    
    # Example 3: Process with BOTH (best quality)
    print("\nEXAMPLE 3: Using BOTH operations")
    print("-" * 40)
    study_both = EdgeDetectionStudy(threshold=100, morphology_operation='both')
    
    # Process dataset
    dataset_folder = 'dataset'
    
    if os.path.exists(dataset_folder):
        # Choose which morphology to use
        print("\nProcessing dataset with CLOSING operation...")
        stats = study_closing.process_dataset(dataset_folder, 'results_closing')
        study_closing.create_summary_report(stats, 'results_closing')
        
    else:
        print(f"\nDataset folder '{dataset_folder}' not found.")
        print("\nTo use this program:")
        print("1. Create a folder named 'dataset'")
        print("2. Add 50-100 images")
        print("3. Run this script")
        print("\nCustom usage:")
        print("  study = EdgeDetectionStudy(threshold=100, morphology_operation='closing')")
        print("  study.process_dataset('your_folder', 'output_folder')")
    
    print("\n" + "="*80)
    print("PROGRAM COMPLETED")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
