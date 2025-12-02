

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Optional
import os
from datetime import time, timedelta
import warnings


class LogisticsDataGenerator:
    """
    Generator for synthetic logistics and delivery data.
    
    This class creates realistic datasets for Vehicle Routing Problems (VRP)
    centered around the Delhi/NCR region in India.
    
    Attributes:
        seed (int): Random seed for reproducibility
        depot (Tuple[float, float]): Central depot coordinates (lat, lon)
        data (Dict): Generated data storage
        
    Example:
        >>> generator = LogisticsDataGenerator(seed=42)
        >>> data = generator.generate_all()
        >>> generator.save_to_csv('output/')
    """
    
    # Delhi/NCR center coordinates
    DEFAULT_DEPOT = (28.6139, 77.2090)
    
    # Coordinate bounds for Delhi region
    LAT_MIN, LAT_MAX = 28.4, 28.8
    LON_MIN, LON_MAX = 77.0, 77.4
    
    # Item categories and sample names for realistic data generation
    ITEM_TEMPLATES = {
        'groceries': [
            'Fresh Milk', 'Organic Eggs', 'Whole Wheat Bread', 'Basmati Rice',
            'Olive Oil', 'Fresh Vegetables Pack', 'Fruit Basket', 'Paneer',
            'Curd', 'Butter', 'Cheese Slices', 'Atta Flour', 'Sugar',
            'Salt', 'Cooking Oil', 'Dal', 'Masala Pack', 'Tea Leaves',
            'Coffee Beans', 'Honey', 'Jam', 'Biscuits', 'Chips', 'Namkeen',
            'Frozen Peas', 'Ice Cream', 'Yogurt', 'Ghee', 'Pickles', 'Sauce'
        ],
        'electronics': [
            'iPhone 15', 'Samsung Galaxy S24', 'MacBook Pro', 'Dell Laptop',
            'iPad Air', 'AirPods Pro', 'Sony Headphones', 'JBL Speaker',
            'Smart Watch', 'Fitness Band', 'Power Bank', 'USB Cable',
            'HDMI Cable', 'Wireless Mouse', 'Mechanical Keyboard', 'Webcam',
            'Monitor Stand', 'Laptop Stand', 'Phone Case', 'Screen Protector',
            'Tablet Cover', 'Charger', 'Extension Cord', 'LED Bulb',
            'Smart Plug', 'Router', 'Hard Drive', 'SSD', 'RAM Module', 'GPU'
        ],
        'medicine': [
            'Paracetamol 500mg', 'Ibuprofen 400mg', 'Vitamin C Tablets',
            'Multivitamin Capsules', 'Cough Syrup', 'Antacid Tablets',
            'Bandages', 'First Aid Kit', 'Thermometer', 'BP Monitor',
            'Glucose Strips', 'Insulin Pen', 'Eye Drops', 'Ear Drops',
            'Nasal Spray', 'Antiseptic Cream', 'Pain Relief Gel',
            'Calcium Tablets', 'Iron Supplements', 'Omega-3 Capsules',
            'Probiotics', 'Antibiotic Ointment', 'Allergy Medicine',
            'Cold Medicine', 'Digestive Enzymes', 'Protein Powder',
            'Hand Sanitizer', 'Face Mask Pack', 'Oximeter', 'Nebulizer'
        ],
        'documents': [
            'Legal Contract', 'Business Proposal', 'Financial Report',
            'Tax Documents', 'Insurance Papers', 'Property Deed',
            'Birth Certificate', 'Passport Copy', 'Visa Documents',
            'Academic Transcripts', 'Degree Certificate', 'Resume Pack',
            'Project Files', 'Architectural Plans', 'Blueprint Set',
            'Legal Notice', 'Court Documents', 'Company Registration',
            'Partnership Deed', 'MOU Documents', 'Agreement Papers',
            'Invoice Bundle', 'Receipt Book', 'Cheque Book', 'Bank Statements',
            'Loan Documents', 'Credit Report', 'Audit Report', 'Balance Sheet',
            'Meeting Minutes'
        ],
        'food': [
            'Biryani Family Pack', 'Pizza Large', 'Burger Combo', 'Pasta Bowl',
            'Sushi Platter', 'Chinese Combo', 'Thali Meal', 'Sandwich Pack',
            'Salad Bowl', 'Soup Container', 'Cake Box', 'Pastry Set',
            'Samosa Pack', 'Kachori Set', 'Chaat Box', 'Dosa Combo',
            'Idli Sambar', 'Paratha Set', 'Naan Bread', 'Curry Container',
            'Fried Rice', 'Noodles Pack', 'Momos Box', 'Spring Rolls',
            'Dessert Box', 'Gulab Jamun', 'Rasgulla Pack', 'Kheer Bowl',
            'Fruit Juice', 'Smoothie Pack'
        ]
    }
    
    VEHICLE_TYPES = ['van', 'truck', 'bike']
    
    def __init__(self, seed: int = 42):
        """
        Initialize the data generator with a random seed.
        
        Args:
            seed (int): Random seed for reproducibility. Default is 42.
        """
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.depot = self.DEFAULT_DEPOT
        self.data: Dict = {}
        self._items_df: Optional[pd.DataFrame] = None
        
    def _reset_rng(self) -> None:
        """Reset the random number generator to ensure reproducibility."""
        self.rng = np.random.default_rng(self.seed)
        
    @staticmethod
    def haversine_distance(lat1: float, lon1: float, 
                          lat2: float, lon2: float) -> float:
        """
        Calculate the great-circle distance between two points on Earth.
        
        Uses the Haversine formula to compute the distance between two points
        specified by their latitude and longitude coordinates.
        
        Args:
            lat1 (float): Latitude of point 1 in degrees
            lon1 (float): Longitude of point 1 in degrees
            lat2 (float): Latitude of point 2 in degrees
            lon2 (float): Longitude of point 2 in degrees
            
        Returns:
            float: Distance between the two points in kilometers
            
        Example:
            >>> LogisticsDataGenerator.haversine_distance(28.6139, 77.2090, 28.5355, 77.3910)
            19.23  # approximately
        """
        # Earth's radius in kilometers
        R = 6371.0
        
        # Convert degrees to radians
        lat1_rad = np.radians(lat1)
        lat2_rad = np.radians(lat2)
        lon1_rad = np.radians(lon1)
        lon2_rad = np.radians(lon2)
        
        # Differences
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        # Haversine formula
        a = np.sin(dlat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        
        return R * c
    
    def generate_items(self, n: int = 500) -> pd.DataFrame:
        """
        Generate a catalog of distinct items with categories and properties.
        
        Creates a dataset of items that can be delivered, with realistic names,
        categories, perishability flags, and weights.
        
        Args:
            n (int): Number of distinct items to generate. Default is 500.
            
        Returns:
            pd.DataFrame: DataFrame containing item data with columns:
                - item_id (str): Unique identifier (e.g., 'ITEM_001')
                - name (str): Descriptive item name
                - category (str): Item category (groceries/electronics/medicine/documents/food)
                - is_perishable (bool): Whether the item is perishable
                - weight_kg (float): Item weight in kilograms
                
        Raises:
            ValueError: If n is less than 1
        """
        if n < 1:
            raise ValueError("Number of items must be at least 1")
            
        items_data = []
        categories = list(self.ITEM_TEMPLATES.keys())
        
        # Define perishability and weight ranges by category
        category_properties = {
            'groceries': {'perishable_prob': 0.6, 'weight_range': (0.1, 5.0)},
            'electronics': {'perishable_prob': 0.0, 'weight_range': (0.1, 15.0)},
            'medicine': {'perishable_prob': 0.3, 'weight_range': (0.05, 2.0)},
            'documents': {'perishable_prob': 0.0, 'weight_range': (0.1, 1.0)},
            'food': {'perishable_prob': 0.95, 'weight_range': (0.2, 3.0)}
        }
        
        used_names = set()
        item_counter = 0
        
        while item_counter < n:
            # Select random category
            category = self.rng.choice(categories)
            base_names = self.ITEM_TEMPLATES[category]
            
            # Generate unique name with variant
            base_name = self.rng.choice(base_names)
            variant = self.rng.integers(1, 100)
            
            # Add variety with size/quantity modifiers
            modifiers = ['', ' - Small', ' - Medium', ' - Large', ' - XL',
                        ' Pack of 2', ' Pack of 3', ' Pack of 6', ' Premium',
                        ' Economy', ' Organic', ' Express', ' Standard']
            modifier = self.rng.choice(modifiers)
            
            full_name = f"{base_name}{modifier} #{variant}"
            
            if full_name in used_names:
                continue
                
            used_names.add(full_name)
            props = category_properties[category]
            
            items_data.append({
                'item_id': f'ITEM_{item_counter + 1:04d}',
                'name': full_name,
                'category': category,
                'is_perishable': self.rng.random() < props['perishable_prob'],
                'weight_kg': round(
                    self.rng.uniform(props['weight_range'][0], props['weight_range'][1]), 
                    2
                )
            })
            item_counter += 1
        
        self._items_df = pd.DataFrame(items_data)
        return self._items_df.copy()
    
    def generate_delivery_points(self, n: int = 1000) -> pd.DataFrame:
        """
        Generate delivery points with coordinates, demand, and time windows.
        
        Creates a dataset of delivery locations within the Delhi/NCR region,
        each with associated delivery requirements and constraints.
        
        Args:
            n (int): Number of delivery points to generate. Default is 1000.
            
        Returns:
            pd.DataFrame: DataFrame containing delivery point data with columns:
                - id (str): Unique identifier (e.g., 'DP_0001')
                - latitude (float): Latitude coordinate (28.4-28.8)
                - longitude (float): Longitude coordinate (77.0-77.4)
                - demand (int): Delivery demand in units (1-100)
                - time_window_start (str): Start of delivery window (HH:MM format)
                - time_window_end (str): End of delivery window (HH:MM format)
                - priority (int): Priority level (1=highest/urgent, 5=lowest)
                - item_category (str): Reference to item_id from items catalog
                
        Raises:
            ValueError: If n is less than 1
            RuntimeError: If items have not been generated yet
        """
        if n < 1:
            raise ValueError("Number of delivery points must be at least 1")
            
        # Ensure items are generated first
        if self._items_df is None:
            self.generate_items()
            
        delivery_points = []
        
        for i in range(n):
            # Generate coordinates within Delhi region
            # Use gaussian distribution centered around depot for realistic clustering
            lat = self.rng.normal(self.depot[0], 0.08)
            lon = self.rng.normal(self.depot[1], 0.08)
            
            # Clamp to bounds
            lat = np.clip(lat, self.LAT_MIN, self.LAT_MAX)
            lon = np.clip(lon, self.LON_MIN, self.LON_MAX)
            
            # Generate demand (skewed towards smaller values)
            demand = int(self.rng.exponential(30) + 1)
            demand = min(max(demand, 1), 100)
            
            # Generate time window (6:00 - 18:00)
            start_hour = self.rng.integers(6, 18)
            start_minute = self.rng.choice([0, 15, 30, 45])
            
            # Window duration: 1-4 hours
            duration_hours = self.rng.integers(1, 5)
            
            end_hour = start_hour + duration_hours
            end_minute = start_minute
            
            # Cap at 22:00
            if end_hour > 22:
                end_hour = 22
                end_minute = 0
                
            time_start = f"{start_hour:02d}:{start_minute:02d}"
            time_end = f"{end_hour:02d}:{end_minute:02d}"
            
            # Priority: 1 (urgent/perishable) to 5 (standard)
            # Lower numbers are more urgent
            # Weight towards lower priority (less urgent) items
            priority = int(self.rng.exponential(2) + 1)
            priority = min(max(priority, 1), 5)
            
            # Assign item category from generated items
            item_id = self.rng.choice(self._items_df['item_id'].values)
            
            delivery_points.append({
                'id': f'DP_{i + 1:04d}',
                'latitude': round(lat, 6),
                'longitude': round(lon, 6),
                'demand': demand,
                'time_window_start': time_start,
                'time_window_end': time_end,
                'priority': priority,
                'item_category': item_id
            })
            
        return pd.DataFrame(delivery_points)
    
    def generate_vehicles(self, n: int = 100) -> pd.DataFrame:
        """
        Generate a fleet of delivery vehicles with varying characteristics.
        
        Creates a dataset of vehicles with different capacities, speeds,
        and operational costs suitable for delivery operations.
        
        Args:
            n (int): Number of vehicles to generate. Default is 100.
            
        Returns:
            pd.DataFrame: DataFrame containing vehicle data with columns:
                - id (str): Unique identifier (e.g., 'VEH_001')
                - capacity (int): Cargo capacity in units (500-2000)
                - speed_kmh (int): Average speed in km/h (30-60)
                - cost_per_km (float): Operating cost per kilometer (5-15)
                - start_depot_lat (float): Depot latitude coordinate
                - start_depot_lon (float): Depot longitude coordinate
                - vehicle_type (str): Type of vehicle (van/truck/bike)
                
        Raises:
            ValueError: If n is less than 1
        """
        if n < 1:
            raise ValueError("Number of vehicles must be at least 1")
            
        vehicles = []
        
        # Vehicle type characteristics
        type_properties = {
            'bike': {
                'capacity_range': (50, 200),
                'speed_range': (25, 40),
                'cost_range': (2, 5),
                'weight': 0.2  # Distribution weight
            },
            'van': {
                'capacity_range': (500, 1200),
                'speed_range': (35, 55),
                'cost_range': (8, 12),
                'weight': 0.5
            },
            'truck': {
                'capacity_range': (1200, 2000),
                'speed_range': (30, 45),
                'cost_range': (12, 18),
                'weight': 0.3
            }
        }
        
        # Calculate selection weights
        types = list(type_properties.keys())
        weights = [type_properties[t]['weight'] for t in types]
        weights = np.array(weights) / sum(weights)
        
        for i in range(n):
            # Select vehicle type based on weights
            vehicle_type = self.rng.choice(types, p=weights)
            props = type_properties[vehicle_type]
            
            # Generate characteristics based on type
            capacity = self.rng.integers(
                props['capacity_range'][0], 
                props['capacity_range'][1] + 1
            )
            
            speed = self.rng.integers(
                props['speed_range'][0],
                props['speed_range'][1] + 1
            )
            
            cost = round(
                self.rng.uniform(props['cost_range'][0], props['cost_range'][1]),
                2
            )
            
            vehicles.append({
                'id': f'VEH_{i + 1:03d}',
                'capacity': capacity,
                'speed_kmh': speed,
                'cost_per_km': cost,
                'start_depot_lat': self.depot[0],
                'start_depot_lon': self.depot[1],
                'vehicle_type': vehicle_type
            })
            
        return pd.DataFrame(vehicles)
    
    def generate_traffic_data(self, n: int = 5000) -> pd.DataFrame:
        """
        Generate historical traffic pattern data with rush hour effects.
        
        Creates a dataset of traffic conditions across different road segments,
        times of day, and days of week, with realistic rush hour slowdowns.
        
        Args:
            n (int): Number of traffic records to generate. Default is 5000.
            
        Returns:
            pd.DataFrame: DataFrame containing traffic data with columns:
                - road_segment_id (str): Road segment identifier (e.g., 'RS_0001')
                - hour_of_day (int): Hour of day (0-23)
                - day_of_week (int): Day of week (0=Monday, 6=Sunday)
                - average_speed_factor (float): Speed multiplier (0.3-1.0)
                
        Notes:
            - Rush hours (8-10 AM, 5-7 PM) have lower speed factors (0.3-0.6)
            - Weekend traffic is generally lighter
            - Night hours (10 PM - 6 AM) have higher speed factors
            
        Raises:
            ValueError: If n is less than 1
        """
        if n < 1:
            raise ValueError("Number of traffic records must be at least 1")
            
        traffic_data = []
        
        # Generate unique road segments
        num_segments = min(n // 10, 500)  # Reasonable number of unique segments
        
        for i in range(n):
            segment_id = f'RS_{(i % num_segments) + 1:04d}'
            hour = self.rng.integers(0, 24)
            day = self.rng.integers(0, 7)
            
            # Calculate base speed factor based on time
            # Rush hours: 8-10 AM and 5-7 PM on weekdays
            is_weekday = day < 5
            is_morning_rush = 8 <= hour <= 10
            is_evening_rush = 17 <= hour <= 19
            is_night = hour < 6 or hour >= 22
            
            if is_weekday and (is_morning_rush or is_evening_rush):
                # Heavy traffic during rush hours
                base_factor = self.rng.uniform(0.3, 0.55)
            elif is_weekday and 10 < hour < 17:
                # Moderate daytime traffic
                base_factor = self.rng.uniform(0.6, 0.8)
            elif is_night:
                # Light night traffic
                base_factor = self.rng.uniform(0.85, 1.0)
            elif not is_weekday:
                # Weekend traffic (generally lighter)
                if 10 <= hour <= 20:
                    base_factor = self.rng.uniform(0.65, 0.85)
                else:
                    base_factor = self.rng.uniform(0.8, 1.0)
            else:
                # Default moderate traffic
                base_factor = self.rng.uniform(0.6, 0.85)
            
            # Add some random variation
            noise = self.rng.normal(0, 0.05)
            speed_factor = np.clip(base_factor + noise, 0.3, 1.0)
            
            traffic_data.append({
                'road_segment_id': segment_id,
                'hour_of_day': hour,
                'day_of_week': day,
                'average_speed_factor': round(speed_factor, 3)
            })
            
        return pd.DataFrame(traffic_data)
    
    def compute_distance_matrix(self, points: pd.DataFrame) -> np.ndarray:
        """
        Compute the distance matrix for all delivery points using Haversine formula.
        
        Calculates pairwise distances between all delivery points including
        the depot as the first point (index 0).
        
        Args:
            points (pd.DataFrame): DataFrame with 'latitude' and 'longitude' columns
            
        Returns:
            np.ndarray: Square matrix of shape (n+1, n+1) where n is the number 
                of delivery points. Index 0 represents the depot. Distances are
                in kilometers.
                
        Raises:
            ValueError: If points DataFrame is missing required columns
            
        Example:
            >>> matrix = generator.compute_distance_matrix(delivery_points)
            >>> distance_from_depot_to_point_5 = matrix[0, 5]
            >>> distance_between_points_3_and_7 = matrix[3, 7]
        """
        required_cols = ['latitude', 'longitude']
        if not all(col in points.columns for col in required_cols):
            raise ValueError(f"DataFrame must contain columns: {required_cols}")
            
        n = len(points)
        
        # Include depot as first point
        all_lats = np.concatenate([[self.depot[0]], points['latitude'].values])
        all_lons = np.concatenate([[self.depot[1]], points['longitude'].values])
        
        total_points = n + 1
        distance_matrix = np.zeros((total_points, total_points))
        
        # Vectorized computation for efficiency
        for i in range(total_points):
            for j in range(i + 1, total_points):
                dist = self.haversine_distance(
                    all_lats[i], all_lons[i],
                    all_lats[j], all_lons[j]
                )
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist
                
        return np.round(distance_matrix, 4)
    
    def generate_all(self) -> Dict:
        """
        Generate all datasets for the VRP problem.
        
        Generates delivery points, vehicles, items, traffic data, and
        computes the distance matrix. Stores results in self.data.
        
        Returns:
            Dict: Dictionary containing all generated data:
                - 'delivery_points': DataFrame of delivery locations
                - 'vehicles': DataFrame of vehicle fleet
                - 'items': DataFrame of item catalog
                - 'traffic': DataFrame of traffic patterns
                - 'distance_matrix': numpy array of pairwise distances
                - 'depot': Tuple of depot coordinates (lat, lon)
                
        Example:
            >>> generator = LogisticsDataGenerator(seed=42)
            >>> data = generator.generate_all()
            >>> print(f"Generated {len(data['delivery_points'])} delivery points")
        """
        # Reset RNG for reproducibility
        self._reset_rng()
        
        print("Generating items catalog...")
        items_df = self.generate_items(n=500)
        
        print("Generating delivery points...")
        delivery_points_df = self.generate_delivery_points(n=1000)
        
        print("Generating vehicle fleet...")
        vehicles_df = self.generate_vehicles(n=100)
        
        print("Generating traffic data...")
        traffic_df = self.generate_traffic_data(n=5000)
        
        print("Computing distance matrix...")
        distance_matrix = self.compute_distance_matrix(delivery_points_df)
        
        self.data = {
            'delivery_points': delivery_points_df,
            'vehicles': vehicles_df,
            'items': items_df,
            'traffic': traffic_df,
            'distance_matrix': distance_matrix,
            'depot': self.depot
        }
        
        print("Data generation complete!")
        return self.data
    
    def save_to_csv(self, output_dir: str = 'data/') -> None:
        """
        Save all generated data to CSV files.
        
        Saves each DataFrame to a separate CSV file and the distance matrix
        to a compressed numpy file.
        
        Args:
            output_dir (str): Directory path for output files. Default is 'data/'.
                Directory will be created if it doesn't exist.
                
        Raises:
            RuntimeError: If no data has been generated yet
            OSError: If unable to create output directory or write files
            
        Output Files:
            - delivery_points.csv: Delivery location data
            - vehicles.csv: Vehicle fleet data
            - items.csv: Item catalog data
            - traffic.csv: Traffic pattern data
            - distance_matrix.npy: Numpy array of distances
            - depot.csv: Depot coordinates
        """
        if not self.data:
            raise RuntimeError(
                "No data has been generated yet. Call generate_all() first."
            )
            
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Save DataFrames to CSV
        csv_files = {
            'delivery_points': 'delivery_points.csv',
            'vehicles': 'vehicles.csv',
            'items': 'items.csv',
            'traffic': 'traffic.csv'
        }
        
        for key, filename in csv_files.items():
            filepath = os.path.join(output_dir, filename)
            self.data[key].to_csv(filepath, index=False)
            print(f"Saved {filepath}")
            
        # Save distance matrix as numpy file
        matrix_path = os.path.join(output_dir, 'distance_matrix.npy')
        np.save(matrix_path, self.data['distance_matrix'])
        print(f"Saved {matrix_path}")
        
        # Save depot coordinates
        depot_path = os.path.join(output_dir, 'depot.csv')
        pd.DataFrame({
            'latitude': [self.depot[0]],
            'longitude': [self.depot[1]]
        }).to_csv(depot_path, index=False)
        print(f"Saved {depot_path}")
        
        print(f"\nAll data saved to '{output_dir}' directory")
        
    def get_summary(self) -> str:
        """
        Get a summary of the generated data.
        
        Returns:
            str: Formatted summary string with dataset statistics
            
        Raises:
            RuntimeError: If no data has been generated yet
        """
        if not self.data:
            raise RuntimeError(
                "No data has been generated yet. Call generate_all() first."
            )
            
        dp = self.data['delivery_points']
        veh = self.data['vehicles']
        items = self.data['items']
        traffic = self.data['traffic']
        dm = self.data['distance_matrix']
        
        summary = f"""
╔══════════════════════════════════════════════════════════════════╗
║              VRP DATA GENERATION SUMMARY                         ║
╠══════════════════════════════════════════════════════════════════╣
║  DELIVERY POINTS: {len(dp):,}                                         ║
║    - Latitude range:  {dp['latitude'].min():.4f} to {dp['latitude'].max():.4f}           ║
║    - Longitude range: {dp['longitude'].min():.4f} to {dp['longitude'].max():.4f}           ║
║    - Total demand:    {dp['demand'].sum():,} units                          ║
║    - Avg demand:      {dp['demand'].mean():.1f} units                             ║
║    - Priority dist:   {dict(dp['priority'].value_counts().sort_index())}    ║
╠══════════════════════════════════════════════════════════════════╣
║  VEHICLES: {len(veh)}                                                   ║
║    - Types:           {dict(veh['vehicle_type'].value_counts())}           ║
║    - Total capacity:  {veh['capacity'].sum():,} units                        ║
║    - Avg capacity:    {veh['capacity'].mean():.0f} units                          ║
║    - Speed range:     {veh['speed_kmh'].min()}-{veh['speed_kmh'].max()} km/h                           ║
╠══════════════════════════════════════════════════════════════════╣
║  ITEMS: {len(items)}                                                     ║
║    - Categories:      {dict(items['category'].value_counts())}  ║
║    - Perishable:      {items['is_perishable'].sum()} ({100*items['is_perishable'].mean():.1f}%)                          ║
╠══════════════════════════════════════════════════════════════════╣
║  TRAFFIC RECORDS: {len(traffic):,}                                       ║
║    - Road segments:   {traffic['road_segment_id'].nunique()}                                    ║
║    - Avg speed factor: {traffic['average_speed_factor'].mean():.3f}                           ║
╠══════════════════════════════════════════════════════════════════╣
║  DISTANCE MATRIX: {dm.shape[0]} x {dm.shape[1]}                               ║
║    - Max distance:    {dm.max():.2f} km                                ║
║    - Avg distance:    {dm[dm > 0].mean():.2f} km                                ║
╠══════════════════════════════════════════════════════════════════╣
║  DEPOT: ({self.depot[0]}, {self.depot[1]})                          ║
╚══════════════════════════════════════════════════════════════════╝
"""
        return summary


def main():
    """
    Main function to generate and save VRP logistics data.
    
    Creates a LogisticsDataGenerator instance, generates all datasets,
    saves them to CSV files, and prints a summary.
    
    Returns:
        Dict: Dictionary containing all generated data
    """
    print("=" * 60)
    print("   VRP Logistics Data Generator")
    print("   Generating synthetic data for Delhi/NCR region")
    print("=" * 60)
    print()
    
    # Initialize generator with seed for reproducibility
    generator = LogisticsDataGenerator(seed=42)
    
    # Generate all data
    data = generator.generate_all()
    
    # Save to CSV files
    generator.save_to_csv(output_dir='data/')
    
    # Print summary
    print(generator.get_summary())
    
    # Print quick stats
    print(f"\n{'=' * 60}")
    print("Quick Stats:")
    print(f"  - Generated {len(data['delivery_points']):,} delivery points")
    print(f"  - Generated {len(data['vehicles'])} vehicles")
    print(f"  - Generated {len(data['items'])} distinct items")
    print(f"  - Generated {len(data['traffic']):,} traffic records")
    print(f"  - Distance matrix shape: {data['distance_matrix'].shape}")
    print(f"  - Depot location: {data['depot']}")
    print("=" * 60)
    
    return data


if __name__ == "__main__":
    main()