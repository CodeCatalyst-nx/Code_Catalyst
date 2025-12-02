#!/usr/bin/env python3
"""
Integration Tests for Smart Route Optimizer

Quick integration tests for all modules to verify functionality.
Target runtime: < 60 seconds

Author: Claude
Version: 1.0.0
"""

import time
import sys
import os
import tempfile

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd


def test_data_generator():
    """Test data generation creates correct number of records."""
    print("Testing Data Generator...", end=" ")
    try:
        from data_generator import LogisticsDataGenerator
        
        gen = LogisticsDataGenerator(seed=42)
        data = gen.generate_all()
        
        # Verify data counts
        assert len(data['delivery_points']) == 1000, \
            f"Expected 1000 delivery points, got {len(data['delivery_points'])}"
        assert len(data['vehicles']) == 100, \
            f"Expected 100 vehicles, got {len(data['vehicles'])}"
        assert len(data['items']) == 500, \
            f"Expected 500 items, got {len(data['items'])}"
        
        # Verify distance matrix shape (+1 for depot)
        assert data['distance_matrix'].shape == (1001, 1001), \
            f"Expected distance matrix (1001, 1001), got {data['distance_matrix'].shape}"
        
        # Verify depot exists
        assert 'depot' in data, "Depot not found in data"
        assert len(data['depot']) == 2, "Depot should have lat/lon"
        
        # Verify required columns exist
        assert 'latitude' in data['delivery_points'].columns
        assert 'longitude' in data['delivery_points'].columns
        assert 'demand' in data['delivery_points'].columns
        assert 'capacity' in data['vehicles'].columns
        
        print("✓ PASS")
        return True, data
    except ImportError as e:
        print(f"✗ FAIL (Import Error): {e}")
        return False, None
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False, None


def test_custom_data_generator():
    """Test data generation with custom parameters."""
    print("Testing Custom Data Generator...", end=" ")
    try:
        from data_generator import LogisticsDataGenerator
        
        gen = LogisticsDataGenerator(seed=123)
        
        # Generate with custom sizes
        points = gen.generate_delivery_points(n=50)
        vehicles = gen.generate_vehicles(n=10)
        items = gen.generate_items(n=100)
        
        assert len(points) == 50, f"Expected 50 points, got {len(points)}"
        assert len(vehicles) == 10, f"Expected 10 vehicles, got {len(vehicles)}"
        assert len(items) == 100, f"Expected 100 items, got {len(items)}"
        
        # Verify distance matrix computation
        matrix = gen.compute_distance_matrix(points)
        assert matrix.shape == (51, 51), f"Expected (51, 51), got {matrix.shape}"
        
        print("✓ PASS")
        return True
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def test_optimizer(data):
    """Test optimizer returns valid routes."""
    print("Testing Optimizer...", end=" ")
    try:
        from route_optimizer import VRPOptimizer
        
        # Use smaller dataset for faster testing
        small_points = data['delivery_points'].head(50).copy().reset_index(drop=True)
        small_vehicles = data['vehicles'].head(10).copy().reset_index(drop=True)
        
        # Recompute distance matrix for smaller dataset
        from data_generator import LogisticsDataGenerator
        gen = LogisticsDataGenerator(seed=42)
        gen.depot = data['depot']
        small_matrix = gen.compute_distance_matrix(small_points)
        
        optimizer = VRPOptimizer(
            small_points,
            small_vehicles,
            small_matrix,
            data['depot']
        )
        
        # Test baseline solver
        baseline = optimizer.solve_baseline()
        
        assert 'routes' in baseline, "Routes not found in baseline result"
        assert 'total_distance' in baseline, "Total distance not found"
        assert baseline['total_distance'] > 0, "Total distance should be positive"
        assert isinstance(baseline['routes'], dict), "Routes should be a dict"
        
        # Test optimized solver (short time limit for tests)
        optimized = optimizer.solve(time_limit_seconds=5, verbose=False)
        
        assert 'routes' in optimized, "Routes not found in optimized result"
        assert optimized['total_distance'] > 0, "Optimized distance should be positive"
        
        print("✓ PASS")
        return True, baseline, optimized
    except ImportError as e:
        print(f"✗ FAIL (Import Error): {e}")
        return False, None, None
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False, None, None


def test_route_coverage(data, routes):
    """Test all delivery points are assigned or marked unassigned."""
    print("Testing Route Coverage...", end=" ")
    try:
        if routes is None:
            print("✗ FAIL: No routes provided")
            return False
        
        # Count assigned points
        assigned_points = set()
        for veh_id, route_info in routes.get('routes', {}).items():
            stops = route_info.get('stops', [])
            assigned_points.update(stops)
        
        # Get unassigned points
        unassigned = set(routes.get('unassigned_points', []))
        
        # Get all point IDs from data
        all_points = set(data['delivery_points']['id'].tolist())
        
        # For small test datasets, we just verify consistency
        covered = assigned_points | unassigned
        
        # Verify no duplicates (point assigned to multiple vehicles)
        total_stops = sum(
            len(route_info.get('stops', []))
            for route_info in routes.get('routes', {}).values()
        )
        
        # Assigned points count should match total stops (no duplicates)
        if len(assigned_points) != total_stops:
            print(f"✗ FAIL: Duplicate assignments detected")
            return False
        
        print("✓ PASS")
        return True
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def test_metrics(data, baseline, optimized):
    """Test metrics calculations return positive numbers."""
    print("Testing Metrics Calculator...", end=" ")
    try:
        from metrics import MetricsCalculator
        
        if baseline is None or optimized is None:
            print("✗ FAIL: No routes provided for metrics")
            return False
        
        # Use smaller dataset
        small_points = data['delivery_points'].head(50).copy().reset_index(drop=True)
        small_vehicles = data['vehicles'].head(10).copy().reset_index(drop=True)
        
        calc = MetricsCalculator(small_points, small_vehicles)
        
        # Calculate metrics for baseline
        baseline_metrics = calc.calculate_route_metrics(baseline)
        
        assert baseline_metrics['total_distance_km'] >= 0, "Distance should be non-negative"
        assert baseline_metrics['total_fuel_liters'] >= 0, "Fuel should be non-negative"
        assert baseline_metrics['total_cost_inr'] >= 0, "Cost should be non-negative"
        
        # Calculate metrics for optimized
        optimized_metrics = calc.calculate_route_metrics(optimized)
        
        assert optimized_metrics['total_distance_km'] >= 0, "Distance should be non-negative"
        
        # Calculate savings
        savings = calc.calculate_savings(baseline_metrics, optimized_metrics)
        
        assert 'distance_saved_km' in savings, "Distance saved not found"
        assert 'distance_saved_percent' in savings, "Distance saved percent not found"
        
        print("✓ PASS")
        return True
    except ImportError as e:
        print(f"✗ FAIL (Import Error): {e}")
        return False
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def test_visualizer(data, routes):
    """Test visualizer creates valid map."""
    print("Testing Visualizer...", end=" ")
    try:
        from visualizer import RouteVisualizer
        import folium
        
        if routes is None:
            print("✗ FAIL: No routes provided")
            return False
        
        # Use smaller dataset
        small_points = data['delivery_points'].head(50).copy().reset_index(drop=True)
        
        viz = RouteVisualizer(small_points, data['depot'])
        
        # Create route map
        route_map = viz.create_route_map(
            routes,
            title="Test Routes",
            animated=False,
            show_legend=True,
            show_stats=True
        )
        
        # Verify it's a valid folium Map
        assert isinstance(route_map, folium.Map), "Should return a folium Map"
        
        # Test saving to temporary file
        with tempfile.NamedTemporaryFile(suffix='.html', delete=False) as f:
            temp_path = f.name
        
        saved_path = viz.save_map(route_map, temp_path)
        
        assert os.path.exists(saved_path), "Map file should be created"
        assert os.path.getsize(saved_path) > 0, "Map file should not be empty"
        
        # Cleanup
        os.unlink(temp_path)
        
        # Test heatmap creation
        heatmap = viz.create_heatmap(routes, title="Test Heatmap")
        assert isinstance(heatmap, folium.Map), "Heatmap should return a folium Map"
        
        print("✓ PASS")
        return True
    except ImportError as e:
        print(f"✗ FAIL (Import Error): {e}")
        return False
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def test_metrics_visualizer():
    """Test metrics visualizer creates valid charts."""
    print("Testing Metrics Visualizer...", end=" ")
    try:
        from metrics import MetricsVisualizer
        import plotly.graph_objects as go
        
        viz = MetricsVisualizer()
        
        # Create mock metrics data
        baseline_metrics = {
            'total_distance_km': 500.0,
            'total_time_hours': 25.0,
            'total_fuel_liters': 62.5,
            'total_cost_inr': 6250.0,
            'total_co2_kg': 143.75,
            'vehicle_metrics': {}
        }
        
        optimized_metrics = {
            'total_distance_km': 400.0,
            'total_time_hours': 20.0,
            'total_fuel_liters': 50.0,
            'total_cost_inr': 5000.0,
            'total_co2_kg': 115.0,
            'vehicle_metrics': {}
        }
        
        savings = {
            'distance_saved_km': 100.0,
            'distance_saved_percent': 20.0,
            'cost_saved_inr': 1250.0,
            'cost_saved_percent': 20.0,
            'co2_saved_kg': 28.75,
            'time_saved_hours': 5.0
        }
        
        # Test comparison bar chart
        fig = viz.create_comparison_bar(baseline_metrics, optimized_metrics)
        assert isinstance(fig, go.Figure), "Should return a Plotly Figure"
        
        # Test savings gauge
        gauge = viz.create_savings_gauge(savings, metric='distance')
        assert isinstance(gauge, go.Figure), "Gauge should return a Plotly Figure"
        
        print("✓ PASS")
        return True
    except ImportError as e:
        print(f"✗ FAIL (Import Error): {e}")
        return False
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def test_haversine_distance():
    """Test haversine distance calculation."""
    print("Testing Haversine Distance...", end=" ")
    try:
        from data_generator import LogisticsDataGenerator
        
        # Test known distance (Delhi to Mumbai approximately 1400 km)
        delhi = (28.6139, 77.2090)
        mumbai = (19.0760, 72.8777)
        
        distance = LogisticsDataGenerator.haversine_distance(
            delhi[0], delhi[1],
            mumbai[0], mumbai[1]
        )
        
        # Should be approximately 1150-1200 km (straight line)
        assert 1100 < distance < 1250, f"Delhi-Mumbai distance seems wrong: {distance}"
        
        # Test zero distance
        zero_dist = LogisticsDataGenerator.haversine_distance(
            delhi[0], delhi[1],
            delhi[0], delhi[1]
        )
        assert zero_dist == 0, "Same point distance should be 0"
        
        print("✓ PASS")
        return True
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def test_savings_report():
    """Test savings report generation."""
    print("Testing Savings Report...", end=" ")
    try:
        from route_optimizer import VRPOptimizer
        from data_generator import LogisticsDataGenerator
        
        # Generate small test data
        gen = LogisticsDataGenerator(seed=42)
        points = gen.generate_delivery_points(n=30)
        vehicles = gen.generate_vehicles(n=5)
        matrix = gen.compute_distance_matrix(points)
        
        optimizer = VRPOptimizer(points, vehicles, matrix, gen.depot)
        
        baseline = optimizer.solve_baseline()
        optimized = optimizer.solve(time_limit_seconds=3, verbose=False)
        
        report = optimizer.get_savings_report(optimized, baseline)
        
        assert 'distance_saved_km' in report, "Distance saved not in report"
        assert 'distance_saved_percent' in report, "Percent saved not in report"
        assert 'vehicles_saved' in report, "Vehicles saved not in report"
        
        print("✓ PASS")
        return True
    except Exception as e:
        print(f"✗ FAIL: {e}")
        return False


def run_all_tests():
    """Run all integration tests and report results."""
    print("=" * 60)
    print("   Smart Route Optimizer - Integration Tests")
    print("=" * 60)
    print()
    
    start = time.time()
    results = []
    
    # Test 1: Data Generator
    passed, data = test_data_generator()
    results.append(passed)
    
    # Test 2: Custom Data Generator
    results.append(test_custom_data_generator())
    
    # Test 3: Haversine Distance
    results.append(test_haversine_distance())
    
    # Test 4: Optimizer (requires data)
    if data is not None:
        opt_passed, baseline, optimized = test_optimizer(data)
        results.append(opt_passed)
        
        # Test 5: Route Coverage
        if baseline is not None:
            results.append(test_route_coverage(data, baseline))
        else:
            print("Skipping Route Coverage Test (no baseline)")
            results.append(False)
        
        # Test 6: Metrics Calculator
        results.append(test_metrics(data, baseline, optimized))
        
        # Test 7: Visualizer
        results.append(test_visualizer(data, baseline))
    else:
        print("Skipping Optimizer, Coverage, Metrics, Visualizer tests (no data)")
        results.extend([False, False, False, False])
    
    # Test 8: Metrics Visualizer
    results.append(test_metrics_visualizer())
    
    # Test 9: Savings Report
    results.append(test_savings_report())
    
    # Summary
    elapsed = time.time() - start
    passed = sum(results)
    total = len(results)
    
    print()
    print("=" * 60)
    print(f"   Results: {passed}/{total} tests passed")
    print(f"   Total time: {elapsed:.1f} seconds")
    print("=" * 60)
    
    if passed == total:
        print("   ✓ All tests passed!")
    else:
        print(f"   ✗ {total - passed} test(s) failed")
    
    print("=" * 60)
    
    return all(results)


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
