#!/usr/bin/env python3
"""
Indigenous ITMS - Integrated Track Monitoring System
SIH25020 - Smart India Hackathon 2025

Railway track irregularity detection system using Raspberry Pi and webcam.
Detects track geometry irregularities and calculates deviation amplitudes.
"""

import cv2
import numpy as np
import time
import os
import json
from datetime import datetime
import threading
import math
from collections import deque
import matplotlib.pyplot as plt
from scipy import signal
import pickle

class ITMSTrackMonitor:
    def __init__(self, camera_index=0):
        """
        Initialize the Integrated Track Monitoring System
        """
        self.camera = cv2.VideoCapture(camera_index)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Track detection parameters
        self.rail_lines = []  # Detected rail lines
        self.track_width_standard = 1435  # Standard gauge in mm
        self.deviation_threshold = 5.0  # mm
        self.alignment_threshold = 2.0  # degrees
        
        # Image processing parameters
        self.canny_low = 50
        self.canny_high = 150
        self.hough_threshold = 100
        self.min_line_length = 200
        self.max_line_gap = 50
        
        # Data storage
        self.irregularities = []
        self.measurement_history = deque(maxlen=1000)
        self.calibration_pixels_per_mm = 1.0  # Will be calibrated
        
        # Create directories
        os.makedirs("irregularities", exist_ok=True)
        os.makedirs("reports", exist_ok=True)
        os.makedirs("calibration", exist_ok=True)
        
        print("ITMS Railway Track Monitor Initialized")
        print(f"Camera resolution: {self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)}x{self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
    
    def calibrate_system(self, frame, known_distance_mm):
        """
        Calibrate the system using a known distance reference
        """
        print("Calibration Mode: Click two points to define known distance")
        print(f"Known distance: {known_distance_mm} mm")
        
        clone = frame.copy()
        points = []
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal clone, points
            
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
                points.append((x, y))
                cv2.circle(clone, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(clone, f"Point {len(points)}", (x+10, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                if len(points) == 2:
                    cv2.line(clone, points[0], points[1], (0, 255, 0), 2)
                    pixel_distance = np.sqrt((points[1][0] - points[0][0])**2 + 
                                           (points[1][1] - points[0][1])**2)
                    cv2.putText(clone, f"Distance: {pixel_distance:.1f} px", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                cv2.imshow("Calibration", clone)
        
        cv2.namedWindow("Calibration")
        cv2.setMouseCallback("Calibration", mouse_callback)
        cv2.imshow("Calibration", clone)
        
        while len(points) < 2:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        if len(points) == 2:
            pixel_distance = np.sqrt((points[1][0] - points[0][0])**2 + 
                                   (points[1][1] - points[0][1])**2)
            self.calibration_pixels_per_mm = pixel_distance / known_distance_mm
            
            # Save calibration
            calibration_data = {
                'pixels_per_mm': self.calibration_pixels_per_mm,
                'calibration_points': points,
                'known_distance_mm': known_distance_mm,
                'timestamp': datetime.now().isoformat()
            }
            
            with open('calibration/calibration.json', 'w') as f:
                json.dump(calibration_data, f, indent=2)
            
            print(f"Calibration complete: {self.calibration_pixels_per_mm:.4f} pixels/mm")
        
        cv2.destroyWindow("Calibration")
    
    def detect_rail_lines(self, frame):
        """
        Detect railway lines using edge detection and Hough transform
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        
        # Apply morphological operations to connect broken lines
        kernel = np.ones((3, 1), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Hough Line Transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 
                               threshold=self.hough_threshold,
                               minLineLength=self.min_line_length,
                               maxLineGap=self.max_line_gap)
        
        rail_lines = []
        
        if lines is not None:
            # Filter lines by angle (rails should be roughly horizontal or at slight angle)
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Calculate angle
                angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                angle = abs(angle)
                
                # Filter for rail-like lines (roughly horizontal, allowing some deviation)
                if angle < 20 or angle > 160:
                    rail_lines.append(line[0])
        
        return rail_lines, edges
    
    def analyze_track_geometry(self, rail_lines, frame_shape):
        """
        Analyze track geometry and detect irregularities
        """
        if len(rail_lines) < 2:
            return None
        
        # Group lines into left and right rails
        left_rails = []
        right_rails = []
        
        frame_center_x = frame_shape[1] // 2
        
        for line in rail_lines:
            x1, y1, x2, y2 = line
            line_center_x = (x1 + x2) // 2
            
            if line_center_x < frame_center_x:
                left_rails.append(line)
            else:
                right_rails.append(line)
        
        if not left_rails or not right_rails:
            return None
        
        # Find the most representative lines for each rail
        left_rail = self.get_best_rail_line(left_rails)
        right_rail = self.get_best_rail_line(right_rails)
        
        # Calculate track width in pixels
        left_center_x = (left_rail[0] + left_rail[2]) // 2
        right_center_x = (right_rail[0] + right_rail[2]) // 2
        track_width_pixels = abs(right_center_x - left_center_x)
        
        # Convert to mm
        track_width_mm = track_width_pixels / self.calibration_pixels_per_mm
        
        # Calculate alignment (parallelism)
        left_angle = math.degrees(math.atan2(left_rail[3] - left_rail[1], 
                                           left_rail[2] - left_rail[0]))
        right_angle = math.degrees(math.atan2(right_rail[3] - right_rail[1], 
                                            right_rail[2] - right_rail[0]))
        
        alignment_deviation = abs(left_angle - right_angle)
        
        # Calculate gauge deviation
        gauge_deviation = abs(track_width_mm - self.track_width_standard)
        
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'track_width_mm': track_width_mm,
            'gauge_deviation_mm': gauge_deviation,
            'alignment_deviation_deg': alignment_deviation,
            'left_rail_angle': left_angle,
            'right_rail_angle': right_angle,
            'left_rail_line': left_rail.tolist(),
            'right_rail_line': right_rail.tolist()
        }
        
        # Check for irregularities
        is_irregular = (gauge_deviation > self.deviation_threshold or 
                       alignment_deviation > self.alignment_threshold)
        
        if is_irregular:
            analysis['irregularity_type'] = []
            if gauge_deviation > self.deviation_threshold:
                analysis['irregularity_type'].append('GAUGE_DEVIATION')
            if alignment_deviation > self.alignment_threshold:
                analysis['irregularity_type'].append('ALIGNMENT_DEVIATION')
        
        return analysis
    
    def get_best_rail_line(self, rail_lines):
        """
        Select the best rail line from multiple detections
        """
        if len(rail_lines) == 1:
            return np.array(rail_lines[0])
        
        # Calculate line lengths and select the longest
        best_line = None
        max_length = 0
        
        for line in rail_lines:
            x1, y1, x2, y2 = line
            length = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            if length > max_length:
                max_length = length
                best_line = line
        
        return np.array(best_line)
    
    def save_irregularity(self, frame, analysis):
        """
        Save irregular frame and analysis data
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save frame
        frame_filename = f"irregularities/irregular_frame_{timestamp}.jpg"
        cv2.imwrite(frame_filename, frame)
        
        # Save analysis
        analysis_filename = f"irregularities/analysis_{timestamp}.json"
        with open(analysis_filename, 'w') as f:
            json.dump(analysis, f, indent=2)
        
        print(f"Irregularity saved: {frame_filename}")
        return frame_filename, analysis_filename
    
    def draw_analysis_overlay(self, frame, analysis):
        """
        Draw analysis results on the frame
        """
        if analysis is None:
            return frame
        
        overlay = frame.copy()
        
        # Draw rail lines
        if 'left_rail_line' in analysis:
            left_line = analysis['left_rail_line']
            cv2.line(overlay, (left_line[0], left_line[1]), 
                    (left_line[2], left_line[3]), (0, 255, 0), 3)
            cv2.putText(overlay, "LEFT RAIL", (left_line[0], left_line[1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        if 'right_rail_line' in analysis:
            right_line = analysis['right_rail_line']
            cv2.line(overlay, (right_line[0], right_line[1]), 
                    (right_line[2], right_line[3]), (0, 255, 0), 3)
            cv2.putText(overlay, "RIGHT RAIL", (right_line[0], right_line[1]-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw measurements
        y_offset = 30
        cv2.putText(overlay, f"Track Width: {analysis['track_width_mm']:.1f} mm", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_offset += 30
        gauge_color = (0, 0, 255) if analysis['gauge_deviation_mm'] > self.deviation_threshold else (0, 255, 0)
        cv2.putText(overlay, f"Gauge Deviation: {analysis['gauge_deviation_mm']:.1f} mm", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, gauge_color, 2)
        
        y_offset += 30
        align_color = (0, 0, 255) if analysis['alignment_deviation_deg'] > self.alignment_threshold else (0, 255, 0)
        cv2.putText(overlay, f"Alignment Dev: {analysis['alignment_deviation_deg']:.1f}°", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, align_color, 2)
        
        # Draw irregularity warning
        if 'irregularity_type' in analysis:
            cv2.rectangle(overlay, (10, frame.shape[0]-80), (400, frame.shape[0]-10), (0, 0, 255), -1)
            cv2.putText(overlay, "IRREGULARITY DETECTED!", (15, frame.shape[0]-50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(overlay, f"Type: {', '.join(analysis['irregularity_type'])}", 
                       (15, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return overlay
    
    def generate_report(self):
        """
        Generate a comprehensive monitoring report
        """
        if not self.measurement_history:
            print("No measurement data available for report")
            return
        
        # Convert to list for analysis
        measurements = list(self.measurement_history)
        
        # Extract data for analysis
        gauge_deviations = [m['gauge_deviation_mm'] for m in measurements if m is not None]
        alignment_deviations = [m['alignment_deviation_deg'] for m in measurements if m is not None]
        timestamps = [m['timestamp'] for m in measurements if m is not None]
        
        # Calculate statistics
        report = {
            'report_generated': datetime.now().isoformat(),
            'total_measurements': len(measurements),
            'gauge_statistics': {
                'mean_deviation': np.mean(gauge_deviations),
                'max_deviation': np.max(gauge_deviations),
                'std_deviation': np.std(gauge_deviations),
                'irregularities_count': len([d for d in gauge_deviations if d > self.deviation_threshold])
            },
            'alignment_statistics': {
                'mean_deviation': np.mean(alignment_deviations),
                'max_deviation': np.max(alignment_deviations),
                'std_deviation': np.std(alignment_deviations),
                'irregularities_count': len([d for d in alignment_deviations if d > self.alignment_threshold])
            },
            'irregularities_detected': len(self.irregularities)
        }
        
        # Save report
        report_filename = f"reports/track_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Report generated: {report_filename}")
        return report
    
    def run_monitoring(self):
        """
        Main monitoring loop
        """
        print("Starting track monitoring...")
        print("Press 'c' for calibration, 'r' for report, 'q' to quit")
        
        # Load existing calibration if available
        try:
            with open('calibration/calibration.json', 'r') as f:
                cal_data = json.load(f)
                self.calibration_pixels_per_mm = cal_data['pixels_per_mm']
                print(f"Loaded calibration: {self.calibration_pixels_per_mm:.4f} pixels/mm")
        except FileNotFoundError:
            print("No calibration found. Press 'c' to calibrate the system.")
        
        while True:
            ret, frame = self.camera.read()
            if not ret:
                print("Failed to capture frame")
                break
            
            # Detect rail lines
            rail_lines, edges = self.detect_rail_lines(frame)
            
            # Analyze track geometry
            analysis = None
            if len(rail_lines) >= 2 and self.calibration_pixels_per_mm > 0:
                analysis = self.analyze_track_geometry(rail_lines, frame.shape)
                
                if analysis:
                    # Store measurement
                    self.measurement_history.append(analysis)
                    
                    # Check for irregularities
                    if 'irregularity_type' in analysis:
                        self.irregularities.append(analysis)
                        self.save_irregularity(frame, analysis)
            
            # Draw overlay
            display_frame = self.draw_analysis_overlay(frame, analysis)
            
            # Show edge detection in corner
            edges_small = cv2.resize(edges, (160, 120))
            edges_colored = cv2.cvtColor(edges_small, cv2.COLOR_GRAY2BGR)
            display_frame[10:130, display_frame.shape[1]-170:display_frame.shape[1]-10] = edges_colored
            cv2.putText(display_frame, "Edge Detection", (display_frame.shape[1]-165, 145),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            cv2.imshow("ITMS - Track Monitoring", display_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                print("Starting calibration...")
                self.calibrate_system(frame, 1435)  # Standard gauge
            elif key == ord('r'):
                print("Generating report...")
                self.generate_report()
        
        # Cleanup
        self.camera.release()
        cv2.destroyAllWindows()
        
        # Final report
        final_report = self.generate_report()
        print("\n=== Final Monitoring Report ===")
        if final_report:
            print(f"Total measurements: {final_report['total_measurements']}")
            print(f"Gauge irregularities: {final_report['gauge_statistics']['irregularities_count']}")
            print(f"Alignment irregularities: {final_report['alignment_statistics']['irregularities_count']}")
            print(f"Total irregularities saved: {len(self.irregularities)}")

def main():
    """
    Main function to run the ITMS
    """
    print("Indigenous ITMS - Railway Track Monitoring System")
    print("SIH25020 - Smart India Hackathon 2025")
    print("=" * 50)
    
    # Initialize the system
    monitor = ITMSTrackMonitor(camera_index=0)
    
    # Run monitoring
    try:
        monitor.run_monitoring()
    except KeyboardInterrupt:
        print("\nShutting down system...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        print("System shutdown complete")

if __name__ == "__main__":
    main()