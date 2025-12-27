import numpy as np
import os
from PIL import Image
from pathlib import Path
from scipy import ndimage
import cv2

class EdgeDetectionStudy:
    
    def init(self, morphology_operation='closing', noise_level='auto'):
        self.morphology_operation = morphology_operation
        self.noise_level = noise_level
        self.results = {}
    
    # ============================================
    # IMAGE I/O
    # ============================================
    
    def load_image(self, image_path):
        img = Image.open(image_path)
        arr = np.array(img)
        if len(arr.shape) == 3:
            return arr[:,:,:3] if arr.shape[2] >= 3 else arr[:,:,0]
        return arr
    
    def save_image(self, image_array, save_path):
        Image.fromarray(image_array.astype(np.uint8)).save(save_path)
        
    def rgb_to_grayscale(self, rgb_image):
        if len(rgb_image.shape) == 2:
            return rgb_image
        return (0.299 * rgb_image[:,:,0] + 0.587 * rgb_image[:,:,1] + 0.114 * rgb_image[:,:,2]).astype(np.uint8)
    
    # ============================================
    # NOISE DETECTION (IMPORTANT!)
    # ============================================
    
    def detect_noise_level(self, image):
        """
        Detects noise level in image
        - Checks extreme pixels (very dark or very bright)
        - Checks variance (uniformity)
        Returns: 'high', 'medium', or 'low'
        """
        extreme_pixels = np.sum((image < 10) | (image > 245))
        noise_ratio = extreme_pixels / image.size
        variance = np.var(image)
        
        if noise_ratio > 0.3 or variance < 500:
            return 'high'
        elif noise_ratio > 0.1 or variance < 1500:
            return 'medium'
        return 'low'
    
    # ============================================
    # GAUSSIAN FILTER
    # ============================================
    
    def apply_gaussian(self, image, iterations=2):
        """Apply Gaussian smoothing to reduce noise"""
        kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0
        smoothed = image.astype(float)
        for _ in range(iterations):
            smoothed = ndimage.convolve(smoothed, kernel)
        return np.clip(smoothed, 0, 255).astype(np.uint8)
    
    # ============================================
    # MEDIAN FILTER (REMOVES SALT & PEPPER NOISE)
    # ============================================
    
    def median_filter(self, image, kernel_size=3):
        """
        Median filter - VERY IMPORTANT for removing salt & pepper noise
        Better than Gaussian for isolated noise pixels
        """
        h, w = image.shape
        output = np.zeros_like(image)
        pad = kernel_size // 2
        padded = np.pad(image, pad, mode='edge')
        
        for i in range(h):
            for j in range(w):
                neighborhood = padded[i:i+kernel_size, j:j+kernel_size]
                output[i, j] = np.median(neighborhood)
        
        return output.astype(np.uint8)
    
    def remove_salt_pepper(self, image, kernel_size=3, iterations=1):
        """Apply median filter multiple times for heavy noise"""
        result = image.copy()
        for _ in range(iterations):
            result = self.median_filter(result, kernel_size)
        return result
    
    # ============================================
    # EDGE DETECTION FILTERS
    # ============================================
    
    def apply_sobel(self, image):
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
        grad_x = ndimage.convolve(image.astype(float), sobel_x)
        grad_y = ndimage.convolve(image.astype(float), sobel_y)
        gradient = np.sqrt(grad_x*2 + grad_y*2)
        max_val = gradient.max()
        if max_val > 0:
            return (gradient / max_val * 255).astype(np.uint8)
        return gradient.astype(np.uint8)
    
    def apply_prewitt(self, image):
        prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
        prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
        grad_x = ndimage.convolve(image.astype(float), prewitt_x)
        grad_y = ndimage.convolve(image.astype(float), prewitt_y)
        gradient = np.sqrt(grad_x*2 + grad_y*2)
        max_val = gradient.max()
        if max_val > 0:
            return (gradient / max_val * 255).astype(np.uint8)
        return gradient.astype(np.uint8)
    
    def apply_laplacian(self, image):
        kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
        result = ndimage.convolve(image.astype(float), kernel)
        return np.clip(np.abs(result), 0, 255).astype(np.uint8)
    
    def apply_roberts(self, image):
        h, w = image.shape
        output = np.zeros((h, w), dtype=np.float64)
        for i in range(h-1):
            for j in range(w-1):
                gx = float(image[i, j]) - float(image[i+1, j+1])
                gy = float(image[i, j+1]) - float(image[i+1, j])
                output[i, j] = np.sqrt(gx*2 + gy*2)
        return np.clip(output, 0, 255).astype(np.uint8)
    
    # ============================================
    # CONTRAST ENHANCEMENT (MAKES EDGES CLEARER)
    # ============================================
    
    def enhance_contrast(self, image):
        """
        Histogram stretching - IMPORTANT for making edges more visible
        Stretches pixel values to full 0-255 range
        """
        min_val = np.min(image)
        max_val = np.max(image)
        
        if max_val - min_val == 0:
            return image
        
        enhanced = ((image - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        return enhanced
    
    # ============================================
    # THRESHOLDING
    # ============================================
    
    def apply_threshold(self, image):
        threshold = np.mean(image)
        binary = np.zeros_like(image, dtype=np.uint8)
        binary[image > threshold] = 255
        return binary, threshold
    
    # ============================================
    # MORPHOLOGICAL OPERATIONS
    # ============================================
    
    def dilate(self, image):
        h, w = image.shape
        output = np.zeros_like(image)
        for i in range(1, h-1):
            for j in range(1, w-1):
                output[i, j] = np.max(image[i-1:i+2, j-1:j+2])
        return output
    
    def erode(self, image):
        h, w = image.shape
        output = np.zeros_like(image)
        for i in range(1, h-1):
            for j in range(1, w-1):
                output[i, j] = np.min(image[i-1:i+2, j-1:j+2])
        return output
    
    def closing(self, image):
        return self.erode(self.dilate(image))
    
    def opening(self, image):
        return self.dilate(self.erode(image))
    
    def apply_morphology(self, image):
        if self.morphology_operation == 'closing':
            return self.closing(image)
        elif self.morphology_operation == 'opening':
            return self.opening(image)
        elif self.morphology_operation == 'both':
            return self.closing(self.opening(image))
        return image
    
    # ============================================
    # HOUGH TRANSFORM
    # ============================================
    
    def hough_transform(self, binary_img, theta_res=1.0, rho_res=1.0):
        height, width = binary_img.shape
        diagonal = int(np.sqrt(width * 2 + height * 2))
        max_rho = int(np.sqrt(2) * diagonal)
        num_theta = int(180 / theta_res)
        num_rho = int((2 * max_rho) / rho_res)
        accumulator = np.zeros((num_theta, num_rho), dtype=np.uint64)
        edge_points = np.argwhere(binary_img > 0)
        print(f"\nVoting processing on {len(edge_points)} edge points...")

        for y, x in edge_points:
            for theta_idx in range(num_theta):
                theta_deg = theta_idx * theta_res
                theta_rad = np.deg2rad(theta_deg)
                rho = x * np.cos(theta_rad) + y * np.sin(theta_rad)
                rho_idx = int((rho + max_rho) / rho_res)

                if 0 <= rho_idx < num_rho:
                    accumulator[theta_idx, rho_idx] += 1

        return accumulator, max_rho, num_theta, num_rho, theta_res, rho_res


    def detect_line(self, accumulator, max_rho, num_theta, num_rho, theta_res, rho_res,
                    threshold=100, num_lines=10):
        lines = []
        acc_copy = accumulator.copy()
    
        for _ in range(num_lines):
            max_val = np.max(acc_copy)
            if max_val < threshold:
                break
            max_idx = np.unravel_index(np.argmax(acc_copy), acc_copy.shape)
            theta_idx, rho_idx = max_idx
    
            theta_deg = theta_idx * theta_res
            rho = (rho_idx * rho_res) - max_rho
    
            lines.append((np.deg2rad(theta_deg), rho, max_val))
    
            # Non-maximum suppression
            theta_min = max(0, theta_idx - 10)
            theta_max = min(acc_copy.shape[0], theta_idx + 10)
            rho_min = max(0, rho_idx - 10)
            rho_max = min(acc_copy.shape[1], rho_idx + 10)
            acc_copy[theta_min:theta_max, rho_min:rho_max] = 0
    
        return lines
    
    
    def find_line_segments(self, binary_img, theta, rho, gap_threshold=20, min_length=30):
        height, width = binary_img.shape
        a = np.cos(theta)
        b = np.sin(theta)
    
        segments = []
        if abs(b) > abs(a):  # near-vertical
            x_samples = np.arange(0, width, 1)
            y_samples = ((rho - x_samples * a) / b).astype(int)
        else:  # near-horizontal
            y_samples = np.arange(0, height, 1)
            x_samples = ((rho - y_samples * b) / a).astype(int)
    
        edge_points = []
        for x, y in zip(x_samples, y_samples):
            if 0 <= x < width and 0 <= y < height:
                if np.any(binary_img[max(0, y - 3):min(height, y + 4),
                          max(0, x - 3):min(width, x + 4)] > 0):
                    edge_points.append((x, y))
    
        if len(edge_points) < 2:
            return segments
    
        current_segment = [edge_points[0]]
        for i in range(1, len(edge_points)):
            x1, y1 = edge_points[i - 1]
            x2, y2 = edge_points[i]
            dist = np.sqrt((x2 - x1)*2 + (y2 - y1)*2)
    
            if dist <= gap_threshold:
                current_segment.append(edge_points[i])
            else:
                seg_length = np.sqrt((current_segment[-1][0] - current_segment[0][0])**2 +
                                     (current_segment[-1][1] - current_segment[0][1])**2)
                if seg_length >= min_length:
                    segments.append((current_segment[0][0], current_segment[0][1],
                                     current_segment[-1][0], current_segment[-1][1]))
                current_segment = [edge_points[i]]
    
        if len(current_segment) >= 2:
            seg_length = np.sqrt((current_segment[-1][0] - current_segment[0][0])**2 +
                                 (current_segment[-1][1] - current_segment[0][1])**2)
            if seg_length >= min_length:
                segments.append((current_segment[0][0], current_segment[0][1],
                                 current_segment[-1][0], current_segment[-1][1]))
    
        return segments
    
    
    def draw_line_segments(self, img, lines, binary_img, gap_threshold=20, min_length=30):
        result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img.copy()
        total_segments = 0
    
        for theta, rho, _ in lines:
            segments = self.find_line_segments(binary_img, theta, rho, gap_threshold, min_length)
            for x1, y1, x2, y2 in segments:
                cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
                total_segments += 1
    
        return result, total_segments
    
    # ============================================
    # ADAPTIVE PROCESSING PIPELINE
    # ============================================
    
    def process_single_image(self, image_path, filter_name):
        """
        Adaptive pipeline that adjusts based on noise level
        """
        # Load image
        image = self.load_image(image_path)
        gray = self.rgb_to_grayscale(image)
        
        # Detect noise level
        if self.noise_level == 'auto':
            detected_noise = self.detect_noise_level(gray)
        else:
            detected_noise = self.noise_level
        
        # ADAPTIVE PREPROCESSING based on noise
        if detected_noise == 'high':
            # Heavy noise: median filter first, then strong Gaussian
            cleaned = self.remove_salt_pepper(gray, kernel_size=3, iterations=3)
            smoothed = self.apply_gaussian(cleaned, iterations=5)
        elif detected_noise == 'medium':
            # Medium noise: moderate filtering
            cleaned = self.remove_salt_pepper(gray, kernel_size=3, iterations=2)
            smoothed = self.apply_gaussian(cleaned, iterations=3)
        else:
            # Low noise: standard Gaussian only
            smoothed = self.apply_gaussian(gray, iterations=2)
            cleaned = gray
        
        # Edge detection
        filters = {
            'sobel': self.apply_sobel,
            'prewitt': self.apply_prewitt,
            'laplacian': self.apply_laplacian,
            'roberts': self.apply_roberts
        }
        edges = filters[filter_name](smoothed)
        
        # Contrast enhancement (makes edges clearer)
        edges = self.enhance_contrast(edges)
        
        # Thresholding
        binary, threshold = self.apply_threshold(edges)
        
        # Morphology
        if detected_noise == 'high':
            # For high noise: opening first (remove noise), then closing (connect edges)
            morphed = self.opening(binary)
            morphed = self.closing(morphed)
        else:
            morphed = self.apply_morphology(binary)
        
        # Post-morphology cleaning (if noise was detected)
        if detected_noise != 'low':
            kernel = 5 if detected_noise == 'high' else 3
            final_cleaned = self.remove_salt_pepper(morphed, kernel_size=kernel, iterations=1)
        else:
            final_cleaned = morphed
        
        # Hough transform
        theta_res = 1.0
        rho_res = 1.0
        accumulator, max_rho, thetas, rhos, theta_res, rho_res = self.hough_transform(final_cleaned, theta_res, rho_res)
        lines = self.detect_line(accumulator, max_rho, thetas, rhos, theta_res, rho_res,
                        threshold=100, num_lines=15)
        
        # Draw lines on original
        result_img, total_segments = self.draw_line_segments(
        cleaned, lines, binary,
        gap_threshold=20,
        min_length=30)    
        result_with_lines = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        
        return {
            'original': gray,
            'cleaned': cleaned if detected_noise != 'low' else gray,
            'smoothed': smoothed,
            'edges': edges,
            'binary': binary,
            'morphed': morphed,
            'final_cleaned': final_cleaned,
            'result_with_lines': result_with_lines,
            'num_lines': len(lines),
            'threshold': threshold,
            'filter': filter_name,
            'noise_level': detected_noise
        }
    
    # ============================================
    # DATASET PROCESSING
    # ============================================
    
    def process_dataset(self, dataset_path, output_path='results'):
        os.makedirs(output_path, exist_ok=True)
        
        filters = ['sobel', 'prewitt', 'laplacian', 'roberts']
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(dataset_path).glob(f'*{ext}'))
            image_files.extend(Path(dataset_path).glob(f'*{ext.upper()}'))
        
        for image_path in image_files:
            image_output = os.path.join(output_path, image_path.stem)
            os.makedirs(image_output, exist_ok=True)
            
            for filter_name in filters:
                try:
                    result = self.process_single_image(str(image_path), filter_name)
                    
                    self.save_image(result['edges'], 
                                  os.path.join(image_output, f'{filter_name}_edges.png'))
                    self.save_image(result['morphed'], 
                                  os.path.join(image_output, f'{filter_name}_morphed.png'))
                    self.save_image(result['final_cleaned'], 
                                  os.path.join(image_output, f'{filter_name}_final.png'))
                    self.save_image(result['result_with_lines'], 
                                  os.path.join(image_output, f'{filter_name}_lines.png'))
                    
                    # Store result for analysis
                    self.results[f"{image_path.stem}_{filter_name}"] = result
                except:
                    pass
        
        return len(image_files)


# ============================================
# MAIN EXECUTION
# ============================================

def main():

    operations = ['closing', 'opening', 'both']
    operations = input("Choose morphology operation (closing/opening/both): ").strip().lower()
    if operations not in ['closing', 'opening', 'both']:
        print("Invalid choice. Defaulting to 'closing'.")
        operations = 'closing'

    study = EdgeDetectionStudy(
        morphology_operation=operations,
        noise_level='auto'  # Automatically adapts to image noise
    )
    
    dataset_folder = 'dataset'
    
    if os.path.exists(dataset_folder):
        study.process_dataset(dataset_folder, 'results')


if _name_ == "_main_":
    main()
