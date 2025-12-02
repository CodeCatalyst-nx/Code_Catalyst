"""
Vehicle Routing Problem (VRP) Optimizer using Google OR-Tools

This module provides optimization solutions for the Capacitated Vehicle Routing
Problem (CVRP) with optional time window constraints. It integrates with the
LogisticsDataGenerator to solve real-world delivery routing problems.

Features:
- Capacitated VRP with vehicle capacity constraints
- Optional time window support
- Multiple solving strategies (OR-Tools and baseline heuristics)
- Comprehensive route analysis and savings reports

Author: Claude
Version: 1.0.0
"""

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import time
from dataclasses import dataclass
from enum import Enum


class SolverStatus(Enum):
    """Enumeration of possible solver outcomes."""
    SUCCESS = "success"
    NO_SOLUTION = "no_solution"
    TIMEOUT = "timeout"
    INFEASIBLE = "infeasible"


@dataclass
class RouteInfo:
    """Data class for storing route information."""
    stops: List[str]
    total_distance_km: float
    total_demand: int
    coordinates: List[Tuple[float, float]]
    vehicle_capacity: int
    capacity_utilization: float


class VRPOptimizer:
    """
    Vehicle Routing Problem optimizer using Google OR-Tools.
    
    Solves the Capacitated Vehicle Routing Problem (CVRP) to find optimal
    routes for a fleet of vehicles serving delivery points from a central depot.
    
    Attributes:
        delivery_points (pd.DataFrame): Delivery locations with demands
        vehicles (pd.DataFrame): Vehicle fleet with capacities
        distance_matrix (np.ndarray): Pairwise distances (index 0 = depot)
        depot (Tuple[float, float]): Depot coordinates (lat, lon)
        
    Example:
        >>> optimizer = VRPOptimizer(delivery_points, vehicles, distance_matrix, depot)
        >>> result = optimizer.solve(time_limit_seconds=30)
        >>> print(f"Total distance: {result['total_distance']:.2f} km")
    """
    
    # Scaling factor for converting float distances to integers (OR-Tools requirement)
    DISTANCE_SCALE = 1000
    
    # Time window scale (minutes to internal units)
    TIME_SCALE = 1
    
    def __init__(
        self,
        delivery_points: pd.DataFrame,
        vehicles: pd.DataFrame,
        distance_matrix: np.ndarray,
        depot: Tuple[float, float]
    ):
        """
        Initialize the VRP optimizer.
        
        Args:
            delivery_points (pd.DataFrame): DataFrame with columns:
                - id: Unique identifier
                - latitude, longitude: Coordinates
                - demand: Units to deliver
                - time_window_start, time_window_end: Optional time windows (HH:MM)
                - priority: Delivery priority (1-5)
            vehicles (pd.DataFrame): DataFrame with columns:
                - id: Vehicle identifier
                - capacity: Maximum load capacity
                - speed_kmh: Average speed in km/h
                - cost_per_km: Operating cost per kilometer
            distance_matrix (np.ndarray): Square matrix of distances in km.
                Index 0 represents the depot.
            depot (Tuple[float, float]): Depot location (latitude, longitude)
            
        Raises:
            ValueError: If input data is invalid or inconsistent
        """
        self._validate_inputs(delivery_points, vehicles, distance_matrix)
        
        self.delivery_points = delivery_points.copy()
        self.vehicles = vehicles.copy()
        self.distance_matrix = distance_matrix.copy()
        self.depot = depot
        
        # Create point ID to index mapping (index 0 = depot)
        self.point_id_to_idx = {
            row['id']: i + 1 
            for i, row in self.delivery_points.iterrows()
        }
        self.idx_to_point_id = {v: k for k, v in self.point_id_to_idx.items()}
        self.idx_to_point_id[0] = 'DEPOT'
        
        # Vehicle ID to index mapping
        self.vehicle_id_to_idx = {
            row['id']: i 
            for i, row in self.vehicles.iterrows()
        }
        self.idx_to_vehicle_id = {v: k for k, v in self.vehicle_id_to_idx.items()}
        
        # Precompute scaled integer distance matrix for OR-Tools
        self._scaled_distance_matrix = self._scale_distances(distance_matrix)
        
    def _validate_inputs(
        self,
        delivery_points: pd.DataFrame,
        vehicles: pd.DataFrame,
        distance_matrix: np.ndarray
    ) -> None:
        """Validate input data for consistency and completeness."""
        required_dp_cols = ['id', 'latitude', 'longitude', 'demand']
        required_veh_cols = ['id', 'capacity']
        
        missing_dp = set(required_dp_cols) - set(delivery_points.columns)
        if missing_dp:
            raise ValueError(f"Missing delivery point columns: {missing_dp}")
            
        missing_veh = set(required_veh_cols) - set(vehicles.columns)
        if missing_veh:
            raise ValueError(f"Missing vehicle columns: {missing_veh}")
            
        expected_size = len(delivery_points) + 1  # +1 for depot
        if distance_matrix.shape != (expected_size, expected_size):
            raise ValueError(
                f"Distance matrix shape {distance_matrix.shape} doesn't match "
                f"expected ({expected_size}, {expected_size})"
            )
            
        if not np.allclose(distance_matrix, distance_matrix.T):
            raise ValueError("Distance matrix must be symmetric")
            
        if (delivery_points['demand'] < 0).any():
            raise ValueError("Demand values must be non-negative")
            
        if (vehicles['capacity'] <= 0).any():
            raise ValueError("Vehicle capacities must be positive")
            
    def _scale_distances(self, distance_matrix: np.ndarray) -> np.ndarray:
        """
        Scale distance matrix to integers for OR-Tools.
        
        OR-Tools requires integer values for distances. This method scales
        the float distances by DISTANCE_SCALE and converts to int64.
        
        Args:
            distance_matrix: Float distance matrix in km
            
        Returns:
            Integer distance matrix (scaled)
        """
        return (distance_matrix * self.DISTANCE_SCALE).astype(np.int64)
    
    def _create_data_model(self, use_time_windows: bool = False) -> Dict[str, Any]:
        """
        Prepare data model for OR-Tools solver.
        
        Creates the data dictionary required by OR-Tools constraint solver,
        including distance matrix, demands, capacities, and optional time windows.
        
        Args:
            use_time_windows: Whether to include time window constraints
            
        Returns:
            Dictionary containing all data needed for OR-Tools
        """
        num_locations = len(self.delivery_points) + 1  # +1 for depot
        
        # Demands: depot has 0 demand, then delivery point demands
        demands = [0] + self.delivery_points['demand'].tolist()
        
        # Vehicle capacities
        capacities = self.vehicles['capacity'].tolist()
        
        data = {
            'distance_matrix': self._scaled_distance_matrix.tolist(),
            'demands': demands,
            'vehicle_capacities': capacities,
            'num_vehicles': len(self.vehicles),
            'depot': 0,  # Depot is always index 0
            'num_locations': num_locations,
        }
        
        if use_time_windows and 'time_window_start' in self.delivery_points.columns:
            # Convert time windows to minutes from midnight
            time_windows = [(0, 24 * 60)]  # Depot: always available
            
            for _, row in self.delivery_points.iterrows():
                try:
                    start_parts = row['time_window_start'].split(':')
                    end_parts = row['time_window_end'].split(':')
                    start_min = int(start_parts[0]) * 60 + int(start_parts[1])
                    end_min = int(end_parts[0]) * 60 + int(end_parts[1])
                    time_windows.append((start_min, end_min))
                except (ValueError, AttributeError):
                    # Default to full day if parsing fails
                    time_windows.append((0, 24 * 60))
                    
            data['time_windows'] = time_windows
            
            # Calculate service time based on demand (simplified)
            # Assume 2 minutes base + 0.5 minutes per unit
            service_times = [0]  # Depot has no service time
            for _, row in self.delivery_points.iterrows():
                service_time = 2 + int(row['demand'] * 0.5)
                service_times.append(service_time)
            data['service_times'] = service_times
            
            # Estimate travel times using average vehicle speed
            avg_speed = self.vehicles['speed_kmh'].mean()
            # Time in minutes = distance (km) / speed (km/h) * 60
            time_matrix = (self.distance_matrix / avg_speed * 60).astype(int)
            data['time_matrix'] = time_matrix.tolist()
            
        return data
    
    def solve(
        self,
        time_limit_seconds: int = 30,
        use_time_windows: bool = False,
        first_solution_strategy: int = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC,
        local_search_strategy: int = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Solve the VRP using Google OR-Tools.
        
        Uses constraint programming with configurable first solution and
        local search strategies to find optimized vehicle routes.
        
        Args:
            time_limit_seconds: Maximum solving time in seconds
            use_time_windows: Whether to enforce time window constraints
            first_solution_strategy: OR-Tools first solution strategy
            local_search_strategy: OR-Tools local search metaheuristic
            verbose: Whether to print progress messages
            
        Returns:
            Dictionary containing:
                - routes: Dict of vehicle routes with details
                - total_distance: Total distance traveled (km)
                - total_vehicles_used: Number of vehicles with routes
                - unassigned_points: List of unserved delivery point IDs
                - computation_time_sec: Solver runtime
                - status: Solver status
                
        Example:
            >>> result = optimizer.solve(time_limit_seconds=60, use_time_windows=True)
            >>> for veh_id, route in result['routes'].items():
            ...     print(f"{veh_id}: {len(route['stops'])} stops")
        """
        start_time = time.time()
        
        if verbose:
            print("Creating data model...")
        data = self._create_data_model(use_time_windows)
        
        if verbose:
            print(f"Locations: {data['num_locations']}, Vehicles: {data['num_vehicles']}")
            print(f"Total demand: {sum(data['demands'])}")
            print(f"Total capacity: {sum(data['vehicle_capacities'])}")
        
        # Create routing index manager
        manager = pywrapcp.RoutingIndexManager(
            data['num_locations'],
            data['num_vehicles'],
            data['depot']
        )
        
        # Create routing model
        routing = pywrapcp.RoutingModel(manager)
        
        # Define distance callback
        def distance_callback(from_index: int, to_index: int) -> int:
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return data['distance_matrix'][from_node][to_node]
        
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # Add capacity constraints
        def demand_callback(from_index: int) -> int:
            from_node = manager.IndexToNode(from_index)
            return data['demands'][from_node]
        
        demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
        
        routing.AddDimensionWithVehicleCapacity(
            demand_callback_index,
            0,  # null capacity slack
            data['vehicle_capacities'],
            True,  # start cumul to zero
            'Capacity'
        )
        
        # Add time window constraints if requested
        if use_time_windows and 'time_windows' in data:
            def time_callback(from_index: int, to_index: int) -> int:
                from_node = manager.IndexToNode(from_index)
                to_node = manager.IndexToNode(to_index)
                travel_time = data['time_matrix'][from_node][to_node]
                service_time = data['service_times'][from_node]
                return travel_time + service_time
            
            time_callback_index = routing.RegisterTransitCallback(time_callback)
            
            # Maximum time per vehicle (in minutes): 12 hours
            max_time = 12 * 60
            
            routing.AddDimension(
                time_callback_index,
                30,  # Allow waiting time (slack)
                max_time,
                False,  # Don't force start cumul to zero
                'Time'
            )
            
            time_dimension = routing.GetDimensionOrDie('Time')
            
            # Set time windows for each location
            for location_idx in range(data['num_locations']):
                index = manager.NodeToIndex(location_idx)
                time_window = data['time_windows'][location_idx]
                time_dimension.CumulVar(index).SetRange(
                    time_window[0], time_window[1]
                )
        
        # Allow dropping nodes with a penalty (for infeasible assignments)
        penalty = 100000  # High penalty for dropping deliveries
        for node in range(1, data['num_locations']):
            routing.AddDisjunction([manager.NodeToIndex(node)], penalty)
        
        # Configure search parameters
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = first_solution_strategy
        search_parameters.local_search_metaheuristic = local_search_strategy
        search_parameters.time_limit.seconds = time_limit_seconds
        
        if verbose:
            print(f"Solving with {time_limit_seconds}s time limit...")
        
        # Solve
        solution = routing.SolveWithParameters(search_parameters)
        
        computation_time = time.time() - start_time
        
        # Extract and return results
        if solution:
            if verbose:
                print("Solution found!")
            result = self._extract_routes(manager, routing, solution, data)
            result['computation_time_sec'] = round(computation_time, 2)
            result['status'] = SolverStatus.SUCCESS.value
            return result
        else:
            if verbose:
                print("No solution found.")
            return {
                'routes': {},
                'total_distance': 0.0,
                'total_vehicles_used': 0,
                'unassigned_points': self.delivery_points['id'].tolist(),
                'computation_time_sec': round(computation_time, 2),
                'status': SolverStatus.NO_SOLUTION.value
            }
    
    def _extract_routes(
        self,
        manager: pywrapcp.RoutingIndexManager,
        routing: pywrapcp.RoutingModel,
        solution: pywrapcp.Assignment,
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Extract route details from OR-Tools solution.
        
        Converts the OR-Tools solution format into a user-friendly dictionary
        with route details for each vehicle.
        
        Args:
            manager: OR-Tools index manager
            routing: OR-Tools routing model
            solution: OR-Tools solution object
            data: Data model dictionary
            
        Returns:
            Dictionary with route information
        """
        routes = {}
        total_distance = 0.0
        assigned_nodes = set([0])  # Depot is always "assigned"
        
        for vehicle_idx in range(data['num_vehicles']):
            vehicle_id = self.idx_to_vehicle_id[vehicle_idx]
            index = routing.Start(vehicle_idx)
            
            stops = []
            route_distance = 0.0
            route_demand = 0
            coordinates = []
            
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                
                if node_index != 0:  # Skip depot
                    point_id = self.idx_to_point_id[node_index]
                    stops.append(point_id)
                    assigned_nodes.add(node_index)
                    
                    # Get coordinates
                    point_row = self.delivery_points[
                        self.delivery_points['id'] == point_id
                    ].iloc[0]
                    coordinates.append((point_row['latitude'], point_row['longitude']))
                    
                    # Get demand
                    route_demand += data['demands'][node_index]
                
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                route_distance += self.distance_matrix[
                    manager.IndexToNode(previous_index)
                ][manager.IndexToNode(index)]
            
            # Only include vehicles with actual deliveries
            if stops:
                vehicle_capacity = self.vehicles.iloc[vehicle_idx]['capacity']
                routes[vehicle_id] = {
                    'stops': stops,
                    'total_distance_km': round(route_distance, 2),
                    'total_demand': route_demand,
                    'coordinates': coordinates,
                    'vehicle_capacity': vehicle_capacity,
                    'capacity_utilization': round(route_demand / vehicle_capacity * 100, 1)
                }
                total_distance += route_distance
        
        # Find unassigned points
        all_nodes = set(range(1, data['num_locations']))
        unassigned_nodes = all_nodes - assigned_nodes
        unassigned_points = [
            self.idx_to_point_id[node] 
            for node in unassigned_nodes
        ]
        
        return {
            'routes': routes,
            'total_distance': round(total_distance, 2),
            'total_vehicles_used': len(routes),
            'unassigned_points': unassigned_points
        }
    
    def solve_baseline(self) -> Dict[str, Any]:
        """
        Solve VRP using nearest neighbor heuristic as baseline.
        
        Provides a simple baseline solution for comparison with the
        optimized OR-Tools solution. Uses greedy nearest neighbor
        approach for route construction.
        
        Returns:
            Dictionary with same structure as solve() method
            
        Example:
            >>> baseline = optimizer.solve_baseline()
            >>> optimized = optimizer.solve()
            >>> savings = (baseline['total_distance'] - optimized['total_distance']) 
            ...           / baseline['total_distance'] * 100
        """
        solver = NearestNeighborSolver(
            self.delivery_points,
            self.vehicles,
            self.distance_matrix,
            self.depot
        )
        return solver.solve()
    
    def get_savings_report(
        self,
        optimized: Dict[str, Any],
        baseline: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate comparison report between optimized and baseline solutions.
        
        Calculates various metrics to quantify the improvement from
        using optimization over simple heuristics.
        
        Args:
            optimized: Result from solve() method
            baseline: Result from solve_baseline() method
            
        Returns:
            Dictionary containing:
                - distance_saved_km: Absolute distance reduction
                - distance_saved_percent: Percentage distance reduction
                - vehicles_saved: Reduction in vehicles used
                - avg_route_distance_optimized: Average km per route (optimized)
                - avg_route_distance_baseline: Average km per route (baseline)
                - avg_utilization_optimized: Average capacity utilization (optimized)
                - avg_utilization_baseline: Average capacity utilization (baseline)
                - unassigned_diff: Change in unassigned points
        """
        opt_dist = optimized['total_distance']
        base_dist = baseline['total_distance']
        
        distance_saved = base_dist - opt_dist
        distance_saved_pct = (distance_saved / base_dist * 100) if base_dist > 0 else 0
        
        # Calculate average route distances
        opt_routes = optimized.get('routes', {})
        base_routes = baseline.get('routes', {})
        
        avg_opt_dist = (
            np.mean([r['total_distance_km'] for r in opt_routes.values()])
            if opt_routes else 0
        )
        avg_base_dist = (
            np.mean([r['total_distance_km'] for r in base_routes.values()])
            if base_routes else 0
        )
        
        # Calculate average capacity utilization
        avg_opt_util = (
            np.mean([r['capacity_utilization'] for r in opt_routes.values()])
            if opt_routes else 0
        )
        avg_base_util = (
            np.mean([r['capacity_utilization'] for r in base_routes.values()])
            if base_routes else 0
        )
        
        return {
            'distance_saved_km': round(distance_saved, 2),
            'distance_saved_percent': round(distance_saved_pct, 1),
            'vehicles_saved': baseline['total_vehicles_used'] - optimized['total_vehicles_used'],
            'avg_route_distance_optimized': round(avg_opt_dist, 2),
            'avg_route_distance_baseline': round(avg_base_dist, 2),
            'avg_utilization_optimized': round(avg_opt_util, 1),
            'avg_utilization_baseline': round(avg_base_util, 1),
            'unassigned_diff': len(baseline['unassigned_points']) - len(optimized['unassigned_points']),
            'optimized_time_sec': optimized.get('computation_time_sec', 0),
            'baseline_time_sec': baseline.get('computation_time_sec', 0)
        }
    
    def get_route_summary(self, result: Dict[str, Any]) -> str:
        """
        Generate a formatted summary of the routing solution.
        
        Args:
            result: Result dictionary from solve() or solve_baseline()
            
        Returns:
            Formatted string with route details
        """
        lines = []
        lines.append("=" * 70)
        lines.append("ROUTE OPTIMIZATION SUMMARY")
        lines.append("=" * 70)
        lines.append(f"Status: {result.get('status', 'N/A')}")
        lines.append(f"Computation Time: {result.get('computation_time_sec', 0):.2f} seconds")
        lines.append(f"Total Distance: {result['total_distance']:.2f} km")
        lines.append(f"Vehicles Used: {result['total_vehicles_used']}")
        lines.append(f"Unassigned Points: {len(result['unassigned_points'])}")
        lines.append("-" * 70)
        
        for vehicle_id, route in result['routes'].items():
            lines.append(f"\n{vehicle_id}:")
            lines.append(f"  Stops: {len(route['stops'])}")
            lines.append(f"  Distance: {route['total_distance_km']:.2f} km")
            lines.append(f"  Demand: {route['total_demand']} / {route['vehicle_capacity']} "
                        f"({route['capacity_utilization']:.1f}% utilization)")
            if len(route['stops']) <= 10:
                lines.append(f"  Route: DEPOT -> {' -> '.join(route['stops'])} -> DEPOT")
            else:
                lines.append(f"  Route: DEPOT -> {route['stops'][0]} -> ... -> {route['stops'][-1]} -> DEPOT")
        
        if result['unassigned_points']:
            lines.append(f"\nUnassigned Points ({len(result['unassigned_points'])}):")
            if len(result['unassigned_points']) <= 20:
                lines.append(f"  {', '.join(result['unassigned_points'])}")
            else:
                lines.append(f"  {', '.join(result['unassigned_points'][:20])} ...")
        
        lines.append("=" * 70)
        return "\n".join(lines)


class NearestNeighborSolver:
    """
    Baseline VRP solver using nearest neighbor heuristic.
    
    Constructs routes by always visiting the nearest unvisited delivery
    point until vehicle capacity is reached, then starting a new route.
    This provides a simple baseline for comparison with optimized solutions.
    
    Attributes:
        delivery_points (pd.DataFrame): Delivery locations
        vehicles (pd.DataFrame): Vehicle fleet
        distance_matrix (np.ndarray): Pairwise distances
        depot (Tuple[float, float]): Depot coordinates
    """
    
    def __init__(
        self,
        delivery_points: pd.DataFrame,
        vehicles: pd.DataFrame,
        distance_matrix: np.ndarray,
        depot: Tuple[float, float]
    ):
        """
        Initialize the nearest neighbor solver.
        
        Args:
            delivery_points: DataFrame of delivery locations
            vehicles: DataFrame of vehicles
            distance_matrix: Distance matrix (index 0 = depot)
            depot: Depot coordinates (lat, lon)
        """
        self.delivery_points = delivery_points.copy()
        self.vehicles = vehicles.copy()
        self.distance_matrix = distance_matrix.copy()
        self.depot = depot
        
        # Sort vehicles by capacity (largest first for better packing)
        self.vehicles = self.vehicles.sort_values('capacity', ascending=False)
        
    def solve(self) -> Dict[str, Any]:
        """
        Solve VRP using nearest neighbor heuristic.
        
        Algorithm:
        1. For each vehicle (sorted by capacity, largest first):
           a. Start at depot
           b. Find nearest unvisited point that fits remaining capacity
           c. Add to route, update remaining capacity
           d. Repeat until no more points fit
           e. Return to depot
        2. Report any unassigned points
        
        Returns:
            Dictionary with routes and statistics
        """
        start_time = time.time()
        
        routes = {}
        total_distance = 0.0
        unvisited = set(range(1, len(self.delivery_points) + 1))  # Node indices (1-based)
        
        # Create demand lookup (node index -> demand)
        demands = {
            i + 1: row['demand'] 
            for i, row in self.delivery_points.iterrows()
        }
        
        # Create point ID lookup (node index -> point ID)
        point_ids = {
            i + 1: row['id'] 
            for i, row in self.delivery_points.iterrows()
        }
        
        # Process each vehicle
        for _, vehicle in self.vehicles.iterrows():
            if not unvisited:
                break
                
            vehicle_id = vehicle['id']
            capacity = vehicle['capacity']
            remaining_capacity = capacity
            
            current_node = 0  # Start at depot
            route_nodes = []
            route_distance = 0.0
            route_demand = 0
            
            while True:
                # Find nearest unvisited node that fits capacity
                best_node = None
                best_distance = float('inf')
                
                for node in unvisited:
                    if demands[node] <= remaining_capacity:
                        dist = self.distance_matrix[current_node][node]
                        if dist < best_distance:
                            best_distance = dist
                            best_node = node
                
                if best_node is None:
                    break
                    
                # Visit this node
                route_nodes.append(best_node)
                route_distance += best_distance
                route_demand += demands[best_node]
                remaining_capacity -= demands[best_node]
                unvisited.remove(best_node)
                current_node = best_node
            
            # Return to depot if route has deliveries
            if route_nodes:
                route_distance += self.distance_matrix[current_node][0]
                
                # Build route info
                stops = [point_ids[n] for n in route_nodes]
                coordinates = []
                for node in route_nodes:
                    row = self.delivery_points.iloc[node - 1]
                    coordinates.append((row['latitude'], row['longitude']))
                
                routes[vehicle_id] = {
                    'stops': stops,
                    'total_distance_km': round(route_distance, 2),
                    'total_demand': route_demand,
                    'coordinates': coordinates,
                    'vehicle_capacity': capacity,
                    'capacity_utilization': round(route_demand / capacity * 100, 1)
                }
                
                total_distance += route_distance
        
        # Identify unassigned points
        unassigned_points = [point_ids[n] for n in unvisited]
        
        computation_time = time.time() - start_time
        
        return {
            'routes': routes,
            'total_distance': round(total_distance, 2),
            'total_vehicles_used': len(routes),
            'unassigned_points': unassigned_points,
            'computation_time_sec': round(computation_time, 4),
            'status': SolverStatus.SUCCESS.value if not unassigned_points else 'partial_solution'
        }


class ClusterFirstRouteSolver:
    """
    Alternative solver using cluster-first, route-second approach.
    
    Groups delivery points into clusters based on geographic proximity,
    then optimizes routes within each cluster. Can provide better
    solutions for geographically dispersed delivery points.
    """
    
    def __init__(
        self,
        delivery_points: pd.DataFrame,
        vehicles: pd.DataFrame,
        distance_matrix: np.ndarray,
        depot: Tuple[float, float]
    ):
        """Initialize the cluster-first solver."""
        self.delivery_points = delivery_points.copy()
        self.vehicles = vehicles.copy()
        self.distance_matrix = distance_matrix.copy()
        self.depot = depot
        
    def _cluster_points(self, n_clusters: int) -> Dict[int, List[int]]:
        """
        Cluster delivery points using k-means-like approach.
        
        Args:
            n_clusters: Number of clusters to create
            
        Returns:
            Dictionary mapping cluster ID to list of point indices
        """
        # Simple geographic clustering based on distance from depot
        # and angular position
        
        coords = self.delivery_points[['latitude', 'longitude']].values
        depot_lat, depot_lon = self.depot
        
        # Calculate angle and distance from depot for each point
        angles = np.arctan2(
            coords[:, 0] - depot_lat,
            coords[:, 1] - depot_lon
        )
        
        # Sort by angle and divide into clusters
        sorted_indices = np.argsort(angles)
        cluster_size = len(sorted_indices) // n_clusters
        
        clusters = {}
        for i in range(n_clusters):
            start = i * cluster_size
            end = start + cluster_size if i < n_clusters - 1 else len(sorted_indices)
            # Convert to 1-based node indices
            clusters[i] = [idx + 1 for idx in sorted_indices[start:end]]
            
        return clusters
    
    def solve(self, n_clusters: Optional[int] = None) -> Dict[str, Any]:
        """
        Solve using cluster-first, route-second approach.
        
        Args:
            n_clusters: Number of clusters (defaults to number of vehicles)
            
        Returns:
            Dictionary with routes and statistics
        """
        start_time = time.time()
        
        if n_clusters is None:
            n_clusters = len(self.vehicles)
            
        # Cluster points
        clusters = self._cluster_points(n_clusters)
        
        routes = {}
        total_distance = 0.0
        unassigned = []
        
        # Sort vehicles by capacity
        sorted_vehicles = self.vehicles.sort_values('capacity', ascending=False)
        
        # Assign clusters to vehicles and optimize each
        for cluster_id, vehicle_row in zip(clusters.keys(), sorted_vehicles.itertuples()):
            cluster_nodes = clusters[cluster_id]
            
            if not cluster_nodes:
                continue
                
            vehicle_id = vehicle_row.id
            capacity = vehicle_row.capacity
            
            # Use nearest neighbor within cluster
            route_nodes = []
            route_distance = 0.0
            route_demand = 0
            remaining_capacity = capacity
            current_node = 0
            
            cluster_unvisited = set(cluster_nodes)
            
            # Get demands
            demands = {
                i + 1: self.delivery_points.iloc[i]['demand']
                for i in range(len(self.delivery_points))
            }
            
            while cluster_unvisited:
                best_node = None
                best_dist = float('inf')
                
                for node in cluster_unvisited:
                    if demands[node] <= remaining_capacity:
                        dist = self.distance_matrix[current_node][node]
                        if dist < best_dist:
                            best_dist = dist
                            best_node = node
                
                if best_node is None:
                    # Can't fit remaining nodes
                    unassigned.extend([
                        self.delivery_points.iloc[n - 1]['id']
                        for n in cluster_unvisited
                    ])
                    break
                    
                route_nodes.append(best_node)
                route_distance += best_dist
                route_demand += demands[best_node]
                remaining_capacity -= demands[best_node]
                cluster_unvisited.remove(best_node)
                current_node = best_node
            
            if route_nodes:
                route_distance += self.distance_matrix[current_node][0]
                
                stops = [
                    self.delivery_points.iloc[n - 1]['id']
                    for n in route_nodes
                ]
                coordinates = [
                    (self.delivery_points.iloc[n - 1]['latitude'],
                     self.delivery_points.iloc[n - 1]['longitude'])
                    for n in route_nodes
                ]
                
                routes[vehicle_id] = {
                    'stops': stops,
                    'total_distance_km': round(route_distance, 2),
                    'total_demand': route_demand,
                    'coordinates': coordinates,
                    'vehicle_capacity': capacity,
                    'capacity_utilization': round(route_demand / capacity * 100, 1)
                }
                total_distance += route_distance
        
        computation_time = time.time() - start_time
        
        return {
            'routes': routes,
            'total_distance': round(total_distance, 2),
            'total_vehicles_used': len(routes),
            'unassigned_points': unassigned,
            'computation_time_sec': round(computation_time, 4),
            'status': 'success' if not unassigned else 'partial_solution'
        }


def main():
    """
    Main function to demonstrate VRP optimization.
    
    Loads data from the generator, runs both baseline and optimized
    solvers, and produces a comparison report.
    
    Returns:
        Tuple of (optimized_result, baseline_result, savings_report)
    """
    # Import data generator
    try:
        from data_generator import LogisticsDataGenerator
    except ImportError:
        print("Error: data_generator.py not found in current directory.")
        print("Please ensure data_generator.py is in the same directory.")
        return None, None, None
    
    print("=" * 70)
    print("   VRP Route Optimizer")
    print("   Using Google OR-Tools")
    print("=" * 70)
    print()
    
    # Generate test data
    print("Generating test data...")
    generator = LogisticsDataGenerator(seed=42)
    data = generator.generate_all()
    
    print(f"\nData Summary:")
    print(f"  Delivery Points: {len(data['delivery_points'])}")
    print(f"  Vehicles: {len(data['vehicles'])}")
    print(f"  Total Demand: {data['delivery_points']['demand'].sum()}")
    print(f"  Total Capacity: {data['vehicles']['capacity'].sum()}")
    print()
    
    # Create optimizer
    optimizer = VRPOptimizer(
        data['delivery_points'],
        data['vehicles'],
        data['distance_matrix'],
        data['depot']
    )
    
    # Solve baseline first
    print("Running baseline solver (nearest neighbor)...")
    baseline = optimizer.solve_baseline()
    print(f"Baseline completed in {baseline['computation_time_sec']:.4f}s")
    print(f"Baseline distance: {baseline['total_distance']:.2f} km")
    print(f"Baseline vehicles used: {baseline['total_vehicles_used']}")
    print()
    
    # Solve with OR-Tools
    print("Running OR-Tools optimizer...")
    optimized = optimizer.solve(time_limit_seconds=30, use_time_windows=False)
    print()
    
    # Generate comparison report
    report = optimizer.get_savings_report(optimized, baseline)
    
    print("=" * 70)
    print("COMPARISON REPORT")
    print("=" * 70)
    print(f"Distance Saved: {report['distance_saved_km']:.2f} km ({report['distance_saved_percent']:.1f}%)")
    print(f"Vehicles Saved: {report['vehicles_saved']}")
    print(f"Avg Route Distance (Optimized): {report['avg_route_distance_optimized']:.2f} km")
    print(f"Avg Route Distance (Baseline): {report['avg_route_distance_baseline']:.2f} km")
    print(f"Avg Capacity Utilization (Optimized): {report['avg_utilization_optimized']:.1f}%")
    print(f"Avg Capacity Utilization (Baseline): {report['avg_utilization_baseline']:.1f}%")
    print(f"Unassigned Points Difference: {report['unassigned_diff']}")
    print("=" * 70)
    
    # Print detailed route summary for optimized solution
    print("\n" + optimizer.get_route_summary(optimized))
    
    return optimized, baseline, report


if __name__ == "__main__":
    main()